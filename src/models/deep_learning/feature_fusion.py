"""Feature fusion module combining 1D-CNN and Bi-LSTM embeddings with SE attention."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, Field, model_validator
import torch
import torch.nn as nn

from src.core.exceptions import DomainValidationError
from src.models.deep_learning._tensor_utils import (
    count_module_parameters,
    validate_feature_tensor,
)
from src.models.deep_learning.se_attention import SEAttentionConfig, SqueezeExcitation1D


class FeatureFusionConfig(BaseModel):
    """Configuration for CNN + Bi-LSTM feature concatenation, optional SE recalibration, and projection."""

    cnn_feature_dim: int = Field(ge=0)
    bilstm_feature_dim: int = Field(ge=0)
    fusion_dim: int = Field(default=128, gt=0)
    use_se_attention: bool = True
    se_reduction_ratio: int = Field(default=8, ge=1)
    dropout_rate: float = Field(default=0.2, ge=0.0, lt=1.0)

    @model_validator(mode="after")
    def validate_active_branches(self) -> "FeatureFusionConfig":
        """Require at least one non-empty feature branch entering fusion."""
        if self.cnn_feature_dim + self.bilstm_feature_dim <= 0:
            raise ValueError("At least one of cnn_feature_dim or bilstm_feature_dim must be > 0.")
        return self

    @property
    def concat_dim(self) -> int:
        """Combined feature dimension before SE weighting and linear projection."""
        return self.cnn_feature_dim + self.bilstm_feature_dim


@dataclass(frozen=True)
class FeatureFusionOutput:
    """Intermediate and fused representation tensors emitted by ``CNNBiLSTMFeatureFusion``."""

    shared_features: torch.Tensor
    concatenated_features: torch.Tensor
    attended_features: torch.Tensor
    attention_weights: torch.Tensor


class CNNBiLSTMFeatureFusion(nn.Module):
    """Fuse Branch A (1D-CNN) and Branch B (Bi-LSTM) features via SE channel attention.

    Pipeline:
    1. Validate and concatenate `(B, C_cnn)` and `(B, C_bilstm)` -> `(B, C_concat)`.
    2. Reweight concatenated descriptors using `SqueezeExcitation1D`.
    3. Project through `Linear -> LayerNorm -> ReLU -> Dropout` into shared latent `(B, fusion_dim)`.
    """

    def __init__(self, config: FeatureFusionConfig) -> None:
        super().__init__()
        self.config = config
        self.se_attention = (
            SqueezeExcitation1D(
                SEAttentionConfig(
                    channels=config.concat_dim,
                    reduction_ratio=config.se_reduction_ratio,
                )
            )
            if config.use_se_attention
            else None
        )
        proj_layers: list[nn.Module] = [
            nn.Linear(config.concat_dim, config.fusion_dim),
            nn.LayerNorm(config.fusion_dim),
            nn.ReLU(inplace=True),
        ]
        if config.dropout_rate > 0.0:
            proj_layers.append(nn.Dropout(p=config.dropout_rate))
        self.projection = nn.Sequential(*proj_layers)

    @property
    def output_dim(self) -> int:
        """Shared latent feature dimension consumed by downstream multi-task heads."""
        return self.config.fusion_dim

    def count_parameters(self) -> dict[str, int]:
        """Return parameter breakdown including SE attention and projection sublayers."""
        return count_module_parameters(self)

    def forward(
        self,
        cnn_features: torch.Tensor | None,
        bilstm_features: torch.Tensor | None,
    ) -> FeatureFusionOutput:
        """Concatenate active branch features, optionally apply SE attention, and project."""
        active_tensors: list[torch.Tensor] = []
        if self.config.cnn_feature_dim > 0:
            if cnn_features is None:
                raise DomainValidationError("cnn_features cannot be None when cnn_feature_dim > 0.")
            validate_feature_tensor(
                cnn_features,
                expected_channels=self.config.cnn_feature_dim,
                allowed_ndims=(2,),
                tensor_name="cnn_features",
            )
            active_tensors.append(cnn_features)

        if self.config.bilstm_feature_dim > 0:
            if bilstm_features is None:
                raise DomainValidationError(
                    "bilstm_features cannot be None when bilstm_feature_dim > 0."
                )
            validate_feature_tensor(
                bilstm_features,
                expected_channels=self.config.bilstm_feature_dim,
                allowed_ndims=(2,),
                tensor_name="bilstm_features",
            )
            active_tensors.append(bilstm_features)

        if len(active_tensors) == 2 and active_tensors[0].shape[0] != active_tensors[1].shape[0]:
            raise DomainValidationError(
                "Batch size mismatch between cnn_features and bilstm_features.",
                details={
                    "cnn_batch": active_tensors[0].shape[0],
                    "bilstm_batch": active_tensors[1].shape[0],
                },
            )

        concatenated = (
            torch.cat(active_tensors, dim=-1) if len(active_tensors) > 1 else active_tensors[0]
        )
        if self.se_attention is not None:
            se_out = self.se_attention(concatenated)
            attended = se_out.attended_features
            weights = se_out.channel_weights
        else:
            attended = concatenated
            weights = torch.ones_like(concatenated)

        shared = self.projection(attended)
        return FeatureFusionOutput(
            shared_features=shared,
            concatenated_features=concatenated,
            attended_features=attended,
            attention_weights=weights,
        )
