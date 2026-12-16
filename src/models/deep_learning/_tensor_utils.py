"""Shared tensor validation, device resolution, and parameter counting utilities."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

from src.core.exceptions import DomainValidationError

InputLayout = Literal["btc", "bct"]


def resolve_torch_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve configured compute device (`auto`, `cpu`, `cuda`, or explicit device).

    Args:
        device: Requested device specification. `"auto"` selects CUDA when available,
            otherwise CPU.

    Returns:
        Validated ``torch.device`` instance.

    Raises:
        DomainValidationError: If `"cuda"` is explicitly requested on a host without
            CUDA support, or if the device string is invalid.
    """
    if isinstance(device, torch.device):
        if device.type == "cuda" and not torch.cuda.is_available():
            raise DomainValidationError(
                "CUDA device was explicitly requested, but CUDA is unavailable on this host.",
                details={"requested_device": str(device)},
            )
        return device

    normalized = device.strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cpu":
        return torch.device("cpu")
    if normalized == "cuda" or normalized.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise DomainValidationError(
                "CUDA device was explicitly requested, but CUDA is unavailable on this host.",
                details={"requested_device": device},
            )
        try:
            return torch.device(normalized)
        except RuntimeError as exc:
            raise DomainValidationError(
                f"Invalid CUDA device specification '{device}'.",
                details={"requested_device": device, "error": str(exc)},
            ) from exc

    raise DomainValidationError(
        f"Unsupported device '{device}'. Expected 'auto', 'cpu', or 'cuda[:index]'.",
        details={"requested_device": device},
    )


def validate_waveform_tensor(
    waveforms: torch.Tensor,
    *,
    expected_channels: int = 6,
    input_layout: InputLayout = "btc",
    min_sequence_length: int = 1,
    tensor_name: str = "waveforms",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate a 3D six-channel waveform batch and return both `(B, T, C)` and `(B, C, T)` views.

    Args:
        waveforms: Input tensor containing multi-channel waveforms `(Va, Vb, Vc, Ia, Ib, Ic)`.
        expected_channels: Expected channel count (default 6).
        input_layout: `"btc"` for `(batch, time, channels)` or `"bct"` for `(batch, channels, time)`.
        min_sequence_length: Minimum allowed temporal length for downstream conv/pool layers.
        tensor_name: Name used in validation error diagnostics.

    Returns:
        Tuple ``(x_btc, x_bct)`` formatted for sequence (`BiLSTM`) and channel-first (`Conv1d`) layers.

    Raises:
        DomainValidationError: On invalid type, rank, shape, dtype, empty batch, or non-finite values.
    """
    if not isinstance(waveforms, torch.Tensor):
        raise DomainValidationError(
            f"{tensor_name} must be a torch.Tensor, got {type(waveforms).__name__}."
        )
    if waveforms.ndim != 3:
        raise DomainValidationError(
            f"{tensor_name} must be 3-dimensional for layout '{input_layout}', got shape {tuple(waveforms.shape)}.",
            details={"shape": list(waveforms.shape), "input_layout": input_layout},
        )
    if waveforms.shape[0] <= 0:
        raise DomainValidationError(
            f"{tensor_name} batch dimension must be >= 1, got shape {tuple(waveforms.shape)}."
        )
    if not waveforms.is_floating_point():
        raise DomainValidationError(
            f"{tensor_name} must have a floating-point dtype, got {waveforms.dtype}.",
            details={"dtype": str(waveforms.dtype)},
        )
    if not torch.isfinite(waveforms).all():
        raise DomainValidationError(
            f"{tensor_name} contains NaN or infinite values.",
            details={"shape": list(waveforms.shape)},
        )

    if input_layout == "btc":
        seq_len, channels = waveforms.shape[1], waveforms.shape[2]
        if channels != expected_channels:
            raise DomainValidationError(
                f"Expected {expected_channels} channels in {tensor_name} (layout='btc'), got {channels}.",
                details={"shape": list(waveforms.shape), "expected_channels": expected_channels},
            )
        if seq_len < min_sequence_length:
            raise DomainValidationError(
                f"{tensor_name} sequence length {seq_len} is smaller than required minimum {min_sequence_length}.",
                details={"shape": list(waveforms.shape), "min_sequence_length": min_sequence_length},
            )
        x_btc = waveforms
        x_bct = waveforms.transpose(1, 2).contiguous()
        return x_btc, x_bct

    if input_layout == "bct":
        channels, seq_len = waveforms.shape[1], waveforms.shape[2]
        if channels != expected_channels:
            raise DomainValidationError(
                f"Expected {expected_channels} channels in {tensor_name} (layout='bct'), got {channels}.",
                details={"shape": list(waveforms.shape), "expected_channels": expected_channels},
            )
        if seq_len < min_sequence_length:
            raise DomainValidationError(
                f"{tensor_name} sequence length {seq_len} is smaller than required minimum {min_sequence_length}.",
                details={"shape": list(waveforms.shape), "min_sequence_length": min_sequence_length},
            )
        x_bct = waveforms
        x_btc = waveforms.transpose(1, 2).contiguous()
        return x_btc, x_bct

    raise DomainValidationError(
        f"Unsupported input_layout '{input_layout}'. Expected 'btc' or 'bct'.",
        details={"input_layout": input_layout},
    )


def validate_feature_tensor(
    features: torch.Tensor,
    *,
    expected_channels: int,
    allowed_ndims: tuple[int, ...] = (2,),
    tensor_name: str = "features",
) -> None:
    """Validate intermediate 2D `(B, C)` or 3D `(B, C, L)` feature tensors."""
    if not isinstance(features, torch.Tensor):
        raise DomainValidationError(
            f"{tensor_name} must be a torch.Tensor, got {type(features).__name__}."
        )
    if features.ndim not in allowed_ndims:
        raise DomainValidationError(
            f"{tensor_name} rank must be in {allowed_ndims}, got {features.ndim}D shape {tuple(features.shape)}.",
            details={"shape": list(features.shape), "allowed_ndims": list(allowed_ndims)},
        )
    if features.shape[0] <= 0:
        raise DomainValidationError(
            f"{tensor_name} batch dimension must be >= 1, got shape {tuple(features.shape)}."
        )
    if features.shape[1] != expected_channels:
        raise DomainValidationError(
            f"{tensor_name} expected channel/feature dimension {expected_channels}, got {features.shape[1]}.",
            details={"shape": list(features.shape), "expected_channels": expected_channels},
        )
    if features.ndim == 3 and features.shape[2] <= 0:
        raise DomainValidationError(
            f"{tensor_name} temporal length must be >= 1, got shape {tuple(features.shape)}."
        )
    if not features.is_floating_point():
        raise DomainValidationError(
            f"{tensor_name} must have a floating-point dtype, got {features.dtype}."
        )
    if not torch.isfinite(features).all():
        raise DomainValidationError(f"{tensor_name} contains NaN or infinite values.")


def count_module_parameters(module: nn.Module) -> dict[str, int]:
    """Return total, trainable, and non-trainable parameter counts for a PyTorch module."""
    total = sum(param.numel() for param in module.parameters())
    trainable = sum(param.numel() for param in module.parameters() if param.requires_grad)
    return {
        "total_parameters": int(total),
        "trainable_parameters": int(trainable),
        "non_trainable_parameters": int(total - trainable),
    }
