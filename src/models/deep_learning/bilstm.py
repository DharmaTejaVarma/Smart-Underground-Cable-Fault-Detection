"""Branch B: Bidirectional LSTM for long-range temporal pattern learning on three-phase waveforms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field
import torch
import torch.nn as nn

from src.models.deep_learning._tensor_utils import (
    InputLayout,
    count_module_parameters,
    validate_waveform_tensor,
)
from src.models.deep_learning.cnn import compute_physics_augmented_channels

TemporalPoolingStrategy = Literal["mean", "last", "mean_last_proj", "multi_segment"]


class BiLSTMBranchConfig(BaseModel):
    """Configuration for the Bidirectional LSTM temporal branch (Branch B)."""

    input_channels: int = Field(default=6, gt=0)
    hidden_dim: int = Field(default=64, gt=0)
    num_layers: int = Field(default=2, ge=1)
    dropout_rate: float = Field(default=0.2, ge=0.0, lt=1.0)
    normalize_input: bool = True
    input_projection_dim: int | None = Field(default=None, gt=0)
    temporal_downsample_stride: int = Field(default=1, ge=1)
    pooling_strategy: TemporalPoolingStrategy = "mean"
    input_layout: InputLayout = "btc"
    use_physics_channels: bool = False

    @property
    def output_dim(self) -> int:
        """Dimensionality of the bidirectional pooled representation (`2 * hidden_dim`)."""
        return 2 * self.hidden_dim

    @property
    def min_sequence_length(self) -> int:
        """Minimum supported input sequence length."""
        return max(2, self.temporal_downsample_stride)


@dataclass(frozen=True)
class BiLSTMBranchOutput:
    """Outputs emitted by Branch B (Bidirectional LSTM)."""

    pooled_features: torch.Tensor
    sequence_features: torch.Tensor
    last_hidden_state: torch.Tensor


class BiLSTMBranch(nn.Module):
    """Bidirectional LSTM branch modeling pre-fault, fault-inception, and post-fault dynamics.

    Processes the ordered six-channel sequence `(Va, Vb, Vc, Ia, Ib, Ic)` across time steps
    to learn phase-shift evolution, fault decay constants, and DC-offset signatures.
    """

    def __init__(self, config: BiLSTMBranchConfig | None = None) -> None:
        super().__init__()
        self.config = config or BiLSTMBranchConfig()

        self.temporal_downsample = (
            nn.AvgPool1d(
                kernel_size=self.config.temporal_downsample_stride,
                stride=self.config.temporal_downsample_stride,
            )
            if self.config.temporal_downsample_stride > 1
            else None
        )
        eff_channels = (
            20
            if (self.config.use_physics_channels and self.config.input_channels == 6)
            else self.config.input_channels
        )
        self.input_norm = (
            nn.LayerNorm(eff_channels) if self.config.normalize_input else nn.Identity()
        )

        if self.config.input_projection_dim is not None:
            self.input_projection: nn.Module = nn.Sequential(
                nn.Linear(eff_channels, self.config.input_projection_dim),
                nn.ReLU(inplace=True),
            )
            lstm_input_dim = self.config.input_projection_dim
        else:
            self.input_projection = nn.Identity()
            lstm_input_dim = eff_channels

        # PyTorch warns if dropout > 0 when num_layers == 1.
        lstm_dropout = self.config.dropout_rate if self.config.num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=lstm_input_dim,
            hidden_size=self.config.hidden_dim,
            num_layers=self.config.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout,
        )
        if self.config.pooling_strategy == "mean_last_proj":
            self.mean_last_proj: nn.Module | None = nn.Sequential(
                nn.Linear(4 * self.config.hidden_dim, 2 * self.config.hidden_dim),
                nn.ReLU(inplace=True),
            )
        elif self.config.pooling_strategy == "multi_segment":
            self.mean_last_proj = nn.Sequential(
                nn.Linear(8 * self.config.hidden_dim, 2 * self.config.hidden_dim),
                nn.LayerNorm(2 * self.config.hidden_dim),
                nn.ReLU(inplace=True),
            )
        else:
            self.mean_last_proj = None
        self.output_dropout = (
            nn.Dropout(p=self.config.dropout_rate) if self.config.dropout_rate > 0.0 else nn.Identity()
        )

    @property
    def output_dim(self) -> int:
        """Feature dimension produced by ``pooled_features``."""
        return self.config.output_dim

    def count_parameters(self) -> dict[str, int]:
        """Return parameter breakdown for the Bi-LSTM branch."""
        return count_module_parameters(self)

    def forward(
        self,
        waveforms: torch.Tensor,
        *,
        input_layout: InputLayout | None = None,
    ) -> BiLSTMBranchOutput:
        """Extract bidirectional temporal representations from a waveform batch.

        Args:
            waveforms: Tensor of shape `(B, T, C)` for `btc` or `(B, C, T)` for `bct`.
            input_layout: Optional override for input tensor axis layout.

        Returns:
            ``BiLSTMBranchOutput`` containing pooled `(B, 2*H)`, full sequence `(B, T', 2*H)`,
            and final concatenated forward/backward hidden state `(B, 2*H)`.
        """
        layout = input_layout or self.config.input_layout
        x_btc, x_bct = validate_waveform_tensor(
            waveforms,
            expected_channels=self.config.input_channels,
            input_layout=layout,
            min_sequence_length=self.config.min_sequence_length,
            tensor_name="bilstm_input",
        )

        if self.config.use_physics_channels and self.config.input_channels == 6:
            x_aug_bct = compute_physics_augmented_channels(x_bct)
            x_bct_eff = x_aug_bct
            x_btc_eff = x_aug_bct.transpose(1, 2).contiguous()
        else:
            x_bct_eff = x_bct
            x_btc_eff = x_btc

        if self.temporal_downsample is not None:
            x_seq = self.temporal_downsample(x_bct_eff).transpose(1, 2).contiguous()
        else:
            x_seq = x_btc_eff

        x_seq = self.input_norm(x_seq)
        x_seq = self.input_projection(x_seq)

        sequence_features, (hidden_n, _) = self.lstm(x_seq)
        # hidden_n shape: (num_layers * 2, B, hidden_dim); top layer fwd=-2, bwd=-1
        last_hidden_state = torch.cat([hidden_n[-2], hidden_n[-1]], dim=-1)

        if self.config.pooling_strategy == "mean":
            pooled = sequence_features.mean(dim=1)
        elif self.config.pooling_strategy == "last":
            pooled = last_hidden_state
        elif self.config.pooling_strategy == "multi_segment":
            t_len = sequence_features.shape[1]
            q1 = max(1, t_len // 4)
            pre_m = sequence_features[:, :q1, :].mean(dim=1)
            post_m = sequence_features[:, q1:, :].mean(dim=1) if t_len > q1 else pre_m
            post_max = sequence_features[:, q1:, :].amax(dim=1) if t_len > q1 else sequence_features.amax(dim=1)
            combined = torch.cat([pre_m, post_m, post_max, last_hidden_state], dim=-1)
            assert self.mean_last_proj is not None
            pooled = self.mean_last_proj(combined)
        else:
            mean_pooled = sequence_features.mean(dim=1)
            combined = torch.cat([mean_pooled, last_hidden_state], dim=-1)
            assert self.mean_last_proj is not None
            pooled = self.mean_last_proj(combined)

        pooled = self.output_dropout(pooled)
        return BiLSTMBranchOutput(
            pooled_features=pooled,
            sequence_features=sequence_features,
            last_hidden_state=last_hidden_state,
        )
