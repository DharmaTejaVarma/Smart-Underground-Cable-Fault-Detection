"""Multi-task CNN–BiLSTM–SE deep learning architecture and masked multi-task loss.

Architecture Overview:
----------------------
Input:
    Six-channel three-phase electrical waveforms ``(Va, Vb, Vc, Ia, Ib, Ic)``
    with shape ``(B, T, 6)`` (or ``(B, 6, T)`` when ``input_layout="bct"``).

Dual Feature Extraction Branches:
    - Branch A (``CNNBranch``): Multi-layer 1D-CNN with BatchNorm1d, ReLU, MaxPool1d,
      Dropout, and global adaptive average pooling -> ``cnn_features`` ``(B, C_cnn)``.
    - Branch B (``BiLSTMBranch``): Bidirectional LSTM capturing long-range temporal
      fault inception and post-fault dynamics -> ``bilstm_features`` ``(B, 2 * H_lstm)``.

Fusion & Channel Attention:
    - ``CNNBiLSTMFeatureFusion`` concatenates ``[cnn_features, bilstm_features]``,
      applies Squeeze-and-Excitation (``SqueezeExcitation1D``) channel recalibration,
      and projects via Linear -> LayerNorm -> ReLU -> Dropout into ``shared_features``
      ``(B, fusion_dim)``.

Four Separate Task Heads:
    1. Six-class fault classification (``fault_class_logits``: ``(B, 6)``)
       ordered as ``HEALTHY(0), LG(1), LL(2), LLG(3), LLL(4), HIGH_R(5)``.
    2. Continuous fault distance regression in kilometres (``distance_km``: ``(B,)``).
       Masked during loss computation and evaluation so ``HEALTHY`` samples contribute
       exact zero gradient and zero loss.
    3. Binary High-R detection (``high_r_logit``: ``(B,)``, positive iff class == ``HIGH_R``).
    4. Binary cable health classification (``cable_health_logit``: ``(B,)``,
       positive iff class == ``HEALTHY``; fault probability is ``1 - sigmoid(logit)``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator
import torch
import torch.nn as nn

from src.core.config import AppSettings
from src.dataset.labeling import CLASS_TO_INDEX, OPERATING_CLASS_ORDER
from src.models.deep_learning._tensor_utils import (
    InputLayout,
    count_module_parameters,
    resolve_torch_device,
    validate_waveform_tensor,
)
from src.models.deep_learning.bilstm import (
    BiLSTMBranch,
    BiLSTMBranchConfig,
    TemporalPoolingStrategy,
)
from src.models.deep_learning.cnn import CNNBranch, CNNBranchConfig
from src.models.deep_learning.feature_fusion import (
    CNNBiLSTMFeatureFusion,
    FeatureFusionConfig,
)
from src.models.deep_learning.losses import (
    HEALTHY_CLASS_INDEX,
    HIGH_R_CLASS_INDEX,
    DistanceLossType,
    MultiTaskCableFaultLoss,
    MultiTaskLossOutput,
    MultiTaskTargets,
    derive_multitask_targets,
)


def _build_task_head(
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    dropout_rate: float,
) -> nn.Sequential:
    """Create a modular task-specific MLP prediction head."""
    layers: list[nn.Module] = [
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.ReLU(inplace=True),
    ]
    if dropout_rate > 0.0:
        layers.append(nn.Dropout(p=dropout_rate))
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


class MultiTaskModelConfig(BaseModel):
    """Complete architectural configuration for ``CNNBiLSTMSEModel`` and loss weights."""

    architecture: str = "multitask_1d_cnn_bilstm_se"
    device: str = "auto"
    input_layout: InputLayout = "btc"
    input_channels: int = Field(default=6, gt=0)
    sequence_length: int = Field(default=1024, gt=0)
    num_fault_classes: int = Field(default=len(OPERATING_CLASS_ORDER), gt=1)
    cable_length_km: float = Field(default=10.0, gt=0.0)

    # Component toggles (enable clean Phase 10 ablation variants without duplicating code)
    use_cnn: bool = True
    use_bilstm: bool = True
    use_se_attention: bool = True
    use_auxiliary_heads: bool = True

    # Branch A (1D-CNN)
    cnn_channels: tuple[int, ...] = Field(default=(32, 64, 128), min_length=2)
    cnn_kernel_sizes: tuple[int, ...] = Field(default=(7, 5, 3), min_length=2)
    cnn_pool_size: int = Field(default=2, ge=1)
    use_physics_channels: bool = False
    cnn_pooling_mode: Literal["avg", "multi_segment"] = "avg"
    use_spectral_summary: bool = False
    sampling_rate_hz: float = Field(default=50000.0, gt=0.0)

    # Branch B (Bi-LSTM)
    bilstm_hidden_dim: int = Field(default=64, gt=0)
    bilstm_num_layers: int = Field(default=2, ge=1)
    bilstm_normalize_input: bool = True
    bilstm_input_projection_dim: int | None = None
    bilstm_pooling: TemporalPoolingStrategy = "mean"
    bilstm_downsample_stride: int = Field(default=1, ge=1)

    # Fusion & SE attention
    se_reduction_ratio: int = Field(default=8, ge=1)
    fusion_dim: int = Field(default=128, gt=0)
    head_hidden_dim: int = Field(default=64, gt=0)
    dropout_rate: float = Field(default=0.2, ge=0.0, lt=1.0)

    # Multi-task loss weights (for forward/backward tests & Phase 9 trainer)
    classification_loss_weight: float = Field(default=1.0, gt=0.0)
    localization_loss_weight: float = Field(default=1.0, gt=0.0)
    high_r_loss_weight: float = Field(default=0.5, ge=0.0)
    health_loss_weight: float = Field(default=0.5, ge=0.0)
    distance_loss_type: DistanceLossType = "smooth_l1"

    @model_validator(mode="after")
    def validate_active_branches(self) -> "MultiTaskModelConfig":
        """Ensure at least one feature extraction branch (CNN or Bi-LSTM) is enabled."""
        if not self.use_cnn and not self.use_bilstm:
            raise ValueError("At least one of use_cnn or use_bilstm must be True.")
        return self

    @classmethod
    def from_app_settings(cls, settings: AppSettings) -> "MultiTaskModelConfig":
        """Build model configuration directly from validated project ``AppSettings``."""
        m = settings.model
        return cls(
            architecture=m.architecture,
            device=m.device,
            input_layout=m.input_layout,
            input_channels=m.input_channels,
            sequence_length=m.sequence_length,
            num_fault_classes=m.num_fault_classes,
            cable_length_km=settings.cable.length_km,
            cnn_channels=tuple(m.cnn_channels),
            cnn_kernel_sizes=tuple(m.cnn_kernel_sizes),
            cnn_pool_size=m.cnn_pool_size,
            bilstm_hidden_dim=m.bilstm_hidden_dim,
            bilstm_num_layers=m.bilstm_num_layers,
            se_reduction_ratio=m.se_reduction_ratio,
            fusion_dim=m.fusion_dim,
            head_hidden_dim=m.head_hidden_dim,
            dropout_rate=m.dropout_rate,
            classification_loss_weight=m.classification_loss_weight,
            localization_loss_weight=m.localization_loss_weight,
            high_r_loss_weight=m.high_r_loss_weight,
            health_loss_weight=m.health_loss_weight,
            distance_loss_type=m.distance_loss_type,
        )

    def to_cnn_config(self) -> CNNBranchConfig:
        """Create Branch A ``CNNBranchConfig``."""
        return CNNBranchConfig(
            input_channels=self.input_channels,
            conv_channels=self.cnn_channels,
            kernel_sizes=self.cnn_kernel_sizes,
            pool_kernel_size=self.cnn_pool_size,
            dropout_rate=self.dropout_rate,
            input_layout=self.input_layout,
            use_physics_channels=self.use_physics_channels,
            pooling_mode=self.cnn_pooling_mode,
            use_spectral_summary=self.use_spectral_summary,
            sampling_rate_hz=self.sampling_rate_hz,
        )

    def to_bilstm_config(self) -> BiLSTMBranchConfig:
        """Create Branch B ``BiLSTMBranchConfig``."""
        return BiLSTMBranchConfig(
            input_channels=self.input_channels,
            hidden_dim=self.bilstm_hidden_dim,
            num_layers=self.bilstm_num_layers,
            dropout_rate=self.dropout_rate,
            normalize_input=self.bilstm_normalize_input,
            input_projection_dim=self.bilstm_input_projection_dim,
            pooling_strategy=self.bilstm_pooling,
            temporal_downsample_stride=self.bilstm_downsample_stride,
            input_layout=self.input_layout,
            use_physics_channels=self.use_physics_channels,
        )

    def to_fusion_config(self) -> FeatureFusionConfig:
        """Create ``FeatureFusionConfig`` connecting active branches."""
        return FeatureFusionConfig(
            cnn_feature_dim=self.cnn_channels[-1] if self.use_cnn else 0,
            bilstm_feature_dim=(2 * self.bilstm_hidden_dim) if self.use_bilstm else 0,
            fusion_dim=self.fusion_dim,
            use_se_attention=self.use_se_attention,
            se_reduction_ratio=self.se_reduction_ratio,
            dropout_rate=self.dropout_rate,
        )


@dataclass(frozen=True)
class MultiTaskModelOutput:
    """Named outputs from ``CNNBiLSTMSEModel.forward``.

    Attributes:
        fault_class_logits: Raw unnormalized 6-class logits of shape ``(B, num_fault_classes)``.
        distance_km: Continuous fault distance estimate in kilometres of shape ``(B,)``.
        high_r_logit: Binary High-R fault detection logit of shape ``(B,)``.
        cable_health_logit: Binary cable health logit of shape ``(B,)`` where positive
            values indicate ``HEALTHY`` (index 0) and negative indicate a fault condition.
        shared_features: Fused latent representation ``(B, fusion_dim)``.
        cnn_features: Pooled Branch A features ``(B, cnn_out_dim)``.
        bilstm_features: Pooled Branch B features ``(B, 2 * bilstm_hidden_dim)``.
        attention_weights: Squeeze-and-Excitation channel gate weights ``(B, concat_dim)``.
    """

    fault_class_logits: torch.Tensor
    distance_km: torch.Tensor
    high_r_logit: torch.Tensor
    cable_health_logit: torch.Tensor
    shared_features: torch.Tensor
    cnn_features: torch.Tensor
    bilstm_features: torch.Tensor
    attention_weights: torch.Tensor

    def as_dict(self) -> dict[str, torch.Tensor]:
        """Return all named output tensors as a plain dictionary."""
        return {
            "fault_class_logits": self.fault_class_logits,
            "distance_km": self.distance_km,
            "high_r_logit": self.high_r_logit,
            "cable_health_logit": self.cable_health_logit,
            "shared_features": self.shared_features,
            "cnn_features": self.cnn_features,
            "bilstm_features": self.bilstm_features,
            "attention_weights": self.attention_weights,
        }

    def predict_probabilities(self) -> dict[str, torch.Tensor]:
        """Convert raw logits into probabilities and argmax fault class predictions."""
        fault_probs = torch.softmax(self.fault_class_logits, dim=-1)
        cable_healthy_prob = torch.sigmoid(self.cable_health_logit)
        return {
            "fault_class_probs": fault_probs,
            "predicted_class_index": torch.argmax(fault_probs, dim=-1),
            "distance_km": self.distance_km,
            "high_r_prob": torch.sigmoid(self.high_r_logit),
            "cable_healthy_prob": cable_healthy_prob,
            "cable_faulted_prob": 1.0 - cable_healthy_prob,
        }


class CNNBiLSTMSEModel(nn.Module):
    """Proposed dual-branch CNN–BiLSTM–SE multi-task network for underground cable faults."""

    def __init__(self, config: MultiTaskModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or MultiTaskModelConfig()

        cnn_cfg = self.config.to_cnn_config()
        bilstm_cfg = self.config.to_bilstm_config()
        fusion_cfg = self.config.to_fusion_config()

        self.cnn_branch = CNNBranch(cnn_cfg) if self.config.use_cnn else None
        self.bilstm_branch = BiLSTMBranch(bilstm_cfg) if self.config.use_bilstm else None
        self.feature_fusion = CNNBiLSTMFeatureFusion(fusion_cfg)

        in_dim = self.feature_fusion.output_dim
        head_hidden = self.config.head_hidden_dim
        dropout = self.config.dropout_rate

        # Core heads always exist; auxiliary heads can be ablated off in Phase 10 experiments.
        self.fault_classifier_head = _build_task_head(
            in_dim, head_hidden, self.config.num_fault_classes, dropout
        )
        self.distance_regressor_head = _build_task_head(in_dim, head_hidden, 1, dropout)
        self.high_r_head = (
            _build_task_head(in_dim, head_hidden, 1, dropout)
            if self.config.use_auxiliary_heads
            else None
        )
        self.cable_health_head = (
            _build_task_head(in_dim, head_hidden, 1, dropout)
            if self.config.use_auxiliary_heads
            else None
        )

        min_lengths = [
            cnn_cfg.min_sequence_length if self.cnn_branch is not None else 2,
            bilstm_cfg.min_sequence_length if self.bilstm_branch is not None else 2,
        ]
        self._min_sequence_length = max(min_lengths)

    @classmethod
    def from_app_settings(
        cls,
        settings: AppSettings,
        *,
        move_to_device: bool = True,
    ) -> "CNNBiLSTMSEModel":
        """Instantiate model from YAML/Pydantic settings and optionally place on configured device."""
        model = cls(MultiTaskModelConfig.from_app_settings(settings))
        if move_to_device:
            model.to_configured_device()
        return model

    @property
    def device(self) -> torch.device:
        """Current ``torch.device`` of the model parameters."""
        try:
            return next(self.parameters()).device
        except StopIteration:
            return resolve_torch_device(self.config.device)

    def to_configured_device(self) -> "CNNBiLSTMSEModel":
        """Move model parameters onto the resolved compute device (GPU if available when `auto`)."""
        target_device = resolve_torch_device(self.config.device)
        return self.to(target_device)

    def build_loss_fn(self) -> MultiTaskCableFaultLoss:
        """Instantiate the matching ``MultiTaskCableFaultLoss`` configured on this model."""
        return MultiTaskCableFaultLoss(
            classification_weight=self.config.classification_loss_weight,
            localization_weight=self.config.localization_loss_weight,
            high_r_weight=(
                self.config.high_r_loss_weight if self.config.use_auxiliary_heads else 0.0
            ),
            health_weight=(
                self.config.health_loss_weight if self.config.use_auxiliary_heads else 0.0
            ),
            distance_loss_type=self.config.distance_loss_type,
            num_fault_classes=self.config.num_fault_classes,
        )

    @staticmethod
    def _binary_logit_from_multiclass(logits: torch.Tensor, positive_index: int) -> torch.Tensor:
        """Derive parameter-free binary log-odds of ``positive_index`` from 6-class logits."""
        other_indices = [i for i in range(logits.shape[-1]) if i != positive_index]
        return logits[:, positive_index] - torch.logsumexp(logits[:, other_indices], dim=-1)

    def forward(
        self,
        waveforms: torch.Tensor,
        *,
        input_layout: InputLayout | None = None,
    ) -> MultiTaskModelOutput:
        """Run forward pass on six-channel electrical waveforms and return named task outputs.

        Args:
            waveforms: Tensor of shape ``(B, T, 6)`` (default ``btc``) or ``(B, 6, T)`` (``bct``).
            input_layout: Optional axis override matching input tensor orientation.

        Returns:
            ``MultiTaskModelOutput`` with predictions for all four heads plus intermediate embeddings.
        """
        layout = input_layout or self.config.input_layout
        x_btc, x_bct = validate_waveform_tensor(
            waveforms,
            expected_channels=self.config.input_channels,
            input_layout=layout,
            min_sequence_length=self._min_sequence_length,
            tensor_name="model_input",
        )

        batch_size = x_btc.shape[0]
        cnn_feat = (
            self.cnn_branch(x_bct, input_layout="bct").pooled_features
            if self.cnn_branch is not None
            else x_btc.new_zeros((batch_size, 0))
        )
        bilstm_feat = (
            self.bilstm_branch(x_btc, input_layout="btc").pooled_features
            if self.bilstm_branch is not None
            else x_btc.new_zeros((batch_size, 0))
        )
        fusion_out = self.feature_fusion(
            cnn_feat if self.cnn_branch is not None else None,
            bilstm_feat if self.bilstm_branch is not None else None,
        )

        shared = fusion_out.shared_features
        fault_class_logits = self.fault_classifier_head(shared)
        distance_km = self.distance_regressor_head(shared).squeeze(-1)
        high_r_logit = (
            self.high_r_head(shared).squeeze(-1)
            if self.high_r_head is not None
            else self._binary_logit_from_multiclass(fault_class_logits, HIGH_R_CLASS_INDEX)
        )
        cable_health_logit = (
            self.cable_health_head(shared).squeeze(-1)
            if self.cable_health_head is not None
            else self._binary_logit_from_multiclass(fault_class_logits, HEALTHY_CLASS_INDEX)
        )

        return MultiTaskModelOutput(
            fault_class_logits=fault_class_logits,
            distance_km=distance_km,
            high_r_logit=high_r_logit,
            cable_health_logit=cable_health_logit,
            shared_features=shared,
            cnn_features=cnn_feat,
            bilstm_features=bilstm_feat,
            attention_weights=fusion_out.attention_weights,
        )

    def count_parameters(self) -> dict[str, Any]:
        """Return total, trainable, and module-by-module parameter counts."""
        zero_counts = {
            "total_parameters": 0,
            "trainable_parameters": 0,
            "non_trainable_parameters": 0,
        }
        overall = count_module_parameters(self)
        fusion_total = self.feature_fusion.count_parameters()["total_parameters"]
        se_counts = (
            self.feature_fusion.se_attention.count_parameters()
            if self.feature_fusion.se_attention is not None
            else dict(zero_counts)
        )
        breakdown = {
            "cnn_branch": (
                self.cnn_branch.count_parameters() if self.cnn_branch is not None else dict(zero_counts)
            ),
            "bilstm_branch": (
                self.bilstm_branch.count_parameters()
                if self.bilstm_branch is not None
                else dict(zero_counts)
            ),
            "feature_fusion_total": self.feature_fusion.count_parameters(),
            "se_attention": se_counts,
            "fusion_projection_only": fusion_total - se_counts["total_parameters"],
            "fault_classifier_head": count_module_parameters(self.fault_classifier_head),
            "distance_regressor_head": count_module_parameters(self.distance_regressor_head),
            "high_r_head": (
                count_module_parameters(self.high_r_head)
                if self.high_r_head is not None
                else dict(zero_counts)
            ),
            "cable_health_head": (
                count_module_parameters(self.cable_health_head)
                if self.cable_health_head is not None
                else dict(zero_counts)
            ),
        }
        return {
            **overall,
            "breakdown": breakdown,
        }

    def architecture_summary(self) -> dict[str, Any]:
        """Return structured architectural documentation and runtime device readiness."""
        params = self.count_parameters()
        return {
            "architecture": self.config.architecture,
            "framework": "pytorch",
            "configured_device": self.config.device,
            "resolved_device": str(self.device),
            "cuda_available": torch.cuda.is_available(),
            "components_enabled": {
                "use_cnn": self.config.use_cnn,
                "use_bilstm": self.config.use_bilstm,
                "use_se_attention": self.config.use_se_attention,
                "use_auxiliary_heads": self.config.use_auxiliary_heads,
            },
            "input": {
                "channels": ["Va", "Vb", "Vc", "Ia", "Ib", "Ic"],
                "input_channels": self.config.input_channels,
                "default_sequence_length": self.config.sequence_length,
                "min_sequence_length": self._min_sequence_length,
                "input_layout": self.config.input_layout,
            },
            "branches": {
                "branch_a_cnn": (
                    {
                        "type": "1D-CNN (Conv1d + BatchNorm1d + ReLU + MaxPool1d + AdaptiveAvgPool1d)",
                        "conv_channels": list(self.config.cnn_channels),
                        "kernel_sizes": list(self.config.cnn_kernel_sizes),
                        "pool_kernel_size": self.config.cnn_pool_size,
                        "output_dim": self.cnn_branch.output_dim,
                    }
                    if self.cnn_branch is not None
                    else {"enabled": False, "output_dim": 0}
                ),
                "branch_b_bilstm": (
                    {
                        "type": "Bidirectional LSTM",
                        "hidden_dim": self.config.bilstm_hidden_dim,
                        "num_layers": self.config.bilstm_num_layers,
                        "pooling_strategy": self.config.bilstm_pooling,
                        "output_dim": self.bilstm_branch.output_dim,
                    }
                    if self.bilstm_branch is not None
                    else {"enabled": False, "output_dim": 0}
                ),
            },
            "fusion": {
                "concat_dim": self.feature_fusion.config.concat_dim,
                "attention": (
                    f"SqueezeExcitation1D (reduction_ratio={self.config.se_reduction_ratio})"
                    if self.config.use_se_attention
                    else "Disabled (Identity)"
                ),
                "shared_representation_dim": self.config.fusion_dim,
            },
            "output_heads": {
                "fault_classification": {
                    "num_classes": self.config.num_fault_classes,
                    "class_mapping": {
                        op_class.value: idx for op_class, idx in CLASS_TO_INDEX.items()
                    },
                    "output_shape": ["B", self.config.num_fault_classes],
                },
                "fault_distance_regression": {
                    "unit": "km",
                    "cable_length_km": self.config.cable_length_km,
                    "healthy_masking": "Excluded cleanly from loss & gradients when class == HEALTHY",
                    "distance_loss_type": self.config.distance_loss_type,
                    "output_shape": ["B"],
                },
                "high_r_detection": {
                    "target_rule": f"1.0 if class == HIGH_R ({HIGH_R_CLASS_INDEX}) else 0.0",
                    "output_shape": ["B"],
                },
                "cable_health_classification": {
                    "target_rule": f"1.0 if class == HEALTHY ({HEALTHY_CLASS_INDEX}) else 0.0",
                    "output_shape": ["B"],
                },
            },
            "parameters": params,
        }
