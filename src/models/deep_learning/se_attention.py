"""Squeeze-and-Excitation (SE) channel attention module for 1D waveform & fused representations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field
import torch
import torch.nn as nn

from src.models.deep_learning._tensor_utils import (
    count_module_parameters,
    validate_feature_tensor,
)


class SEAttentionConfig(BaseModel):
    """Configuration for 1D Squeeze-and-Excitation channel recalibration."""

    channels: int = Field(gt=0)
    reduction_ratio: int = Field(default=8, ge=1)
    min_bottleneck_dim: int = Field(default=4, ge=1)
    gate_activation: Literal["sigmoid", "hardsigmoid"] = "sigmoid"

    @property
    def bottleneck_dim(self) -> int:
        """Hidden bottleneck width inside the excitation MLP."""
        return max(self.min_bottleneck_dim, self.channels // self.reduction_ratio)


@dataclass(frozen=True)
class SEAttentionOutput:
    """Outputs produced by Squeeze-and-Excitation recalibration."""

    attended_features: torch.Tensor
    channel_weights: torch.Tensor


class SqueezeExcitation1D(nn.Module):
    """Channel-wise Squeeze-and-Excitation attention block (Hu et al., 2018).

    Supports both:
    - 2D fused feature vectors of shape ``(B, C)``
    - 3D temporal feature maps of shape ``(B, C, L)`` (globally squeezed across time ``L``)

    Learns dynamic channel weights in ``[0, 1]`` to emphasize fault-discriminative
    spatial/temporal descriptors (for example high-R transients or phase asymmetry cues).
    """

    def __init__(self, config: SEAttentionConfig) -> None:
        super().__init__()
        self.config = config
        bottleneck = config.bottleneck_dim
        gate: nn.Module = (
            nn.Sigmoid() if config.gate_activation == "sigmoid" else nn.Hardsigmoid(inplace=True)
        )
        self.excitation = nn.Sequential(
            nn.Linear(config.channels, bottleneck, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(bottleneck, config.channels, bias=True),
            gate,
        )

    @property
    def channels(self) -> int:
        """Expected input/output channel dimension."""
        return self.config.channels

    def count_parameters(self) -> dict[str, int]:
        """Return parameter breakdown for the SE attention block."""
        return count_module_parameters(self)

    def forward(self, features: torch.Tensor) -> SEAttentionOutput:
        """Recalibrate feature channels using global squeeze-and-excitation weights.

        Args:
            features: Tensor of shape ``(B, C)`` or ``(B, C, L)``.

        Returns:
            ``SEAttentionOutput`` containing channel-weighted features of identical shape
            to input and channel importance weights of shape ``(B, C)``.
        """
        validate_feature_tensor(
            features,
            expected_channels=self.config.channels,
            allowed_ndims=(2, 3),
            tensor_name="se_input",
        )
        squeezed = features.mean(dim=-1) if features.ndim == 3 else features
        channel_weights = self.excitation(squeezed)
        if features.ndim == 3:
            attended = features * channel_weights.unsqueeze(-1)
        else:
            attended = features * channel_weights
        return SEAttentionOutput(
            attended_features=attended,
            channel_weights=channel_weights,
        )
