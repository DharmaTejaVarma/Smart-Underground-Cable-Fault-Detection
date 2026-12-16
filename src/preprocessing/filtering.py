"""Configurable zero-phase digital filtering for six-channel electrical waveforms."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator
from scipy import signal

from src.core.exceptions import DomainValidationError
from src.simulation.base import CHANNEL_NAMES


class FilterConfig(BaseModel):
    """Configuration for Butterworth or Notch digital filtering."""

    enabled: bool = True
    filter_type: Literal["lowpass", "highpass", "bandpass", "notch", "none"] = "lowpass"
    order: int = Field(ge=1, le=10, default=4)
    cutoff_hz: float | None = Field(default=15000.0, gt=0)
    low_cutoff_hz: float | None = Field(default=None, gt=0)
    high_cutoff_hz: float | None = Field(default=None, gt=0)
    notch_freq_hz: float | None = Field(default=None, gt=0)
    notch_quality: float = Field(default=30.0, gt=0)
    zero_phase: bool = True
    channels: tuple[str, ...] | None = None

    @model_validator(mode="after")
    def validate_filter_parameters(self) -> FilterConfig:
        if not self.enabled or self.filter_type == "none":
            return self
        if self.filter_type in ("lowpass", "highpass") and self.cutoff_hz is None:
            raise ValueError(f"cutoff_hz is required for filter_type='{self.filter_type}'.")
        if self.filter_type == "bandpass":
            if self.low_cutoff_hz is None or self.high_cutoff_hz is None:
                raise ValueError("low_cutoff_hz and high_cutoff_hz are required for bandpass filter.")
            if self.low_cutoff_hz >= self.high_cutoff_hz:
                raise ValueError("low_cutoff_hz must be strictly less than high_cutoff_hz.")
        if self.filter_type == "notch" and self.notch_freq_hz is None:
            raise ValueError("notch_freq_hz is required for notch filter.")
        if self.channels is not None:
            unknown = [c for c in self.channels if c not in CHANNEL_NAMES]
            if unknown:
                raise ValueError(f"Unknown channel(s) in filter config: {unknown}.")
        return self


class DigitalFilter:
    """Applies non-mutating digital filtering along the time axis of waveform tensors."""

    def __init__(self, config: FilterConfig | None = None) -> None:
        self.config = config or FilterConfig()

    def apply(
        self,
        waveforms: np.ndarray,
        *,
        sampling_rate_hz: float,
        channel_names: tuple[str, ...] = CHANNEL_NAMES,
    ) -> np.ndarray:
        """Filter (T, 6) or (N, T, 6) waveforms and return a new filtered array."""
        if waveforms.ndim not in (2, 3):
            raise DomainValidationError(
                f"Expected 2D (T, C) or 3D (N, T, C) waveform array, got shape {list(waveforms.shape)}."
            )
        if sampling_rate_hz <= 0.0:
            raise DomainValidationError("sampling_rate_hz must be positive.")

        output = np.array(waveforms, dtype=np.float64, copy=True)
        cfg = self.config
        if not cfg.enabled or cfg.filter_type == "none":
            return output

        nyquist = 0.5 * sampling_rate_hz
        time_axis = -2
        target_channels = (
            [channel_names.index(c) for c in cfg.channels]
            if cfg.channels is not None
            else list(range(output.shape[-1]))
        )

        if cfg.filter_type in ("lowpass", "highpass"):
            assert cfg.cutoff_hz is not None
            if cfg.cutoff_hz >= nyquist:
                raise DomainValidationError(
                    f"Filter cutoff ({cfg.cutoff_hz} Hz) must be below Nyquist ({nyquist} Hz)."
                )
            sos = signal.butter(
                cfg.order,
                cfg.cutoff_hz / nyquist,
                btype=cfg.filter_type,
                output="sos",
            )
            for ch_idx in target_channels:
                slice_arr = output[..., ch_idx]
                output[..., ch_idx] = (
                    signal.sosfiltfilt(sos, slice_arr, axis=-1)
                    if cfg.zero_phase
                    else signal.sosfilt(sos, slice_arr, axis=-1)
                )
        elif cfg.filter_type == "bandpass":
            assert cfg.low_cutoff_hz is not None and cfg.high_cutoff_hz is not None
            if cfg.high_cutoff_hz >= nyquist:
                raise DomainValidationError(
                    f"Bandpass high_cutoff_hz ({cfg.high_cutoff_hz} Hz) must be below Nyquist ({nyquist} Hz)."
                )
            sos = signal.butter(
                cfg.order,
                [cfg.low_cutoff_hz / nyquist, cfg.high_cutoff_hz / nyquist],
                btype="bandpass",
                output="sos",
            )
            for ch_idx in target_channels:
                slice_arr = output[..., ch_idx]
                output[..., ch_idx] = (
                    signal.sosfiltfilt(sos, slice_arr, axis=-1)
                    if cfg.zero_phase
                    else signal.sosfilt(sos, slice_arr, axis=-1)
                )
        elif cfg.filter_type == "notch":
            assert cfg.notch_freq_hz is not None
            if cfg.notch_freq_hz >= nyquist:
                raise DomainValidationError(
                    f"Notch frequency ({cfg.notch_freq_hz} Hz) must be below Nyquist ({nyquist} Hz)."
                )
            b, a = signal.iirnotch(cfg.notch_freq_hz / nyquist, cfg.notch_quality)
            for ch_idx in target_channels:
                slice_arr = output[..., ch_idx]
                output[..., ch_idx] = (
                    signal.filtfilt(b, a, slice_arr, axis=-1)
                    if cfg.zero_phase
                    else signal.lfilter(b, a, slice_arr, axis=-1)
                )
        else:  # pragma: no cover
            raise DomainValidationError(f"Unsupported filter_type: {cfg.filter_type}")

        _ = time_axis
        return output
