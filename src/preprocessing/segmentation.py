"""Fault-event window segmentation (auto-onset, inception-aligned, and sliding window)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator
from scipy import signal

from src.core.exceptions import DomainValidationError


class SegmentationConfig(BaseModel):
    """Configuration for extracting fixed-length event or sliding windows."""

    mode: Literal["auto_onset", "inception_aligned", "sliding_window"] = "auto_onset"
    window_size_samples: int = Field(ge=16, default=1024)
    pre_event_samples: int = Field(ge=0, default=256)
    stride_samples: int = Field(ge=1, default=256)
    fallback_event_sample: int = Field(ge=0, default=2000)
    nominal_frequency_hz: float = Field(gt=0, default=50.0)
    onset_relative_threshold: float = Field(gt=0, default=0.008)
    onset_sigma_multiplier: float = Field(gt=0, default=6.0)
    min_consecutive_samples: int = Field(ge=1, default=6)
    onset_lowpass_cutoff_hz: float | None = Field(default=3000.0, gt=0)
    onset_edge_skip_samples: int = Field(ge=0, default=150)

    @model_validator(mode="after")
    def validate_window_bounds(self) -> SegmentationConfig:
        if self.pre_event_samples >= self.window_size_samples:
            raise ValueError("pre_event_samples must be strictly less than window_size_samples.")
        return self


@dataclass(slots=True)
class SegmentationOutput:
    """Segmented fixed-length waveform tensor and index/label mappings."""

    X_segments: np.ndarray  # shape (M, W, 6)
    source_indices: np.ndarray  # shape (M,) mapping back to original sample row
    start_samples: np.ndarray  # shape (M,)
    end_samples: np.ndarray  # shape (M,)
    detected_event_samples: np.ndarray  # shape (M,), -1 for sliding_window


class FaultEventSegmenter:
    """Segments six-channel waveforms around fault onset or via sliding windows."""

    def __init__(self, config: SegmentationConfig | None = None) -> None:
        self.config = config or SegmentationConfig()

    def detect_fault_onset_sample(
        self,
        waveform: np.ndarray,
        *,
        sampling_rate_hz: float,
    ) -> int:
        """Detect transient fault onset using noise-immune cycle-difference supervision."""
        cfg = self.config
        total_len = waveform.shape[0]
        cycle_samples = int(round(sampling_rate_hz / cfg.nominal_frequency_hz))

        # Clamp fallback so centered window stays inside [0, total_len].
        fallback = min(max(cfg.pre_event_samples, cfg.fallback_event_sample), total_len - 1)

        if cycle_samples < 4 or total_len <= cycle_samples + 32:
            return fallback

        sub = np.asarray(waveform, dtype=np.float64)
        nyquist = 0.5 * sampling_rate_hz
        if (
            cfg.onset_lowpass_cutoff_hz is not None
            and cfg.onset_lowpass_cutoff_hz < 0.85 * nyquist
            and total_len > 36
        ):
            sos = signal.butter(
                4,
                cfg.onset_lowpass_cutoff_hz / nyquist,
                btype="lowpass",
                output="sos",
            )
            sub = signal.sosfiltfilt(sos, sub, axis=0)

        base_rms = np.sqrt(np.mean(np.square(sub[:cycle_samples]), axis=0))
        base_rms = np.maximum(base_rms, 1e-6)
        if sub.shape[1] >= 6:
            base_rms[:3] = np.maximum(base_rms[:3], 1e-3 * float(np.max(base_rms[:3])) + 1e-6)
            base_rms[3:6] = np.maximum(base_rms[3:6], 1e-2 * float(np.mean(base_rms[3:6])) + 1e-6)

        cycle_diff = np.abs(sub[cycle_samples:] - sub[:-cycle_samples]) / base_rms[None, :]
        max_rel_diff = np.max(cycle_diff, axis=1)

        edge_skip = min(cfg.onset_edge_skip_samples, max(0, len(max_rel_diff) // 4))
        b_end = min(len(max_rel_diff), max(edge_skip + 32, edge_skip + cycle_samples // 2))
        baseline_slice = max_rel_diff[edge_skip:b_end]
        if len(baseline_slice) == 0:
            baseline_slice = max_rel_diff

        med = float(np.median(baseline_slice))
        mad = float(np.median(np.abs(baseline_slice - med)))
        sigma_est = 1.4826 * mad
        threshold = max(cfg.onset_relative_threshold, med + cfg.onset_sigma_multiplier * sigma_est)

        search_slice = max_rel_diff[edge_skip:]
        consec_req = min(cfg.min_consecutive_samples, max(1, len(search_slice)))
        above = (search_slice > threshold).astype(np.int32)
        if consec_req > 1:
            sustained = np.convolve(above, np.ones(consec_req, dtype=np.int32), mode="valid")
            hits = np.flatnonzero(sustained == consec_req)
        else:
            hits = np.flatnonzero(above == 1)

        if len(hits) == 0:
            return fallback
        return int(hits[0] + edge_skip + cycle_samples)

    def _window_bounds_around_event(self, event_sample: int, total_len: int) -> tuple[int, int]:
        w = self.config.window_size_samples
        if total_len < w:
            raise DomainValidationError(
                f"Waveform length ({total_len}) is shorter than window_size_samples ({w})."
            )
        start = event_sample - self.config.pre_event_samples
        start = max(0, min(start, total_len - w))
        return start, start + w

    def segment_batch(
        self,
        waveforms: np.ndarray,
        *,
        sampling_rate_hz: float,
        manifest_df: pd.DataFrame | None = None,
    ) -> SegmentationOutput:
        """Segment (N, T, C) waveforms according to configured SegmentationConfig."""
        if waveforms.ndim != 3:
            raise DomainValidationError(
                f"Expected 3D waveform tensor (N, T, C), got shape {list(waveforms.shape)}."
            )
        n_samples, total_len, n_ch = waveforms.shape
        w = self.config.window_size_samples
        if total_len < w:
            raise DomainValidationError(
                f"Waveform sequence length ({total_len}) < window_size_samples ({w})."
            )

        if self.config.mode == "sliding_window":
            starts = list(range(0, total_len - w + 1, self.config.stride_samples))
            if not starts:
                starts = [0]
            total_windows = n_samples * len(starts)
            segments = np.empty((total_windows, w, n_ch), dtype=waveforms.dtype)
            src_idx = np.empty((total_windows,), dtype=np.int64)
            start_arr = np.empty((total_windows,), dtype=np.int64)
            end_arr = np.empty((total_windows,), dtype=np.int64)
            event_arr = np.full((total_windows,), -1, dtype=np.int64)

            cursor = 0
            for i in range(n_samples):
                for st in starts:
                    segments[cursor] = waveforms[i, st : st + w]
                    src_idx[cursor] = i
                    start_arr[cursor] = st
                    end_arr[cursor] = st + w
                    cursor += 1
            return SegmentationOutput(
                X_segments=segments,
                source_indices=src_idx,
                start_samples=start_arr,
                end_samples=end_arr,
                detected_event_samples=event_arr,
            )

        segments = np.empty((n_samples, w, n_ch), dtype=waveforms.dtype)
        src_idx = np.arange(n_samples, dtype=np.int64)
        start_arr = np.empty((n_samples,), dtype=np.int64)
        end_arr = np.empty((n_samples,), dtype=np.int64)
        event_arr = np.empty((n_samples,), dtype=np.int64)

        has_inception_col = (
            manifest_df is not None and "actual_inception_time_sec" in manifest_df.columns
        )

        for i in range(n_samples):
            if self.config.mode == "inception_aligned":
                event_sample = self.config.fallback_event_sample
                if has_inception_col and manifest_df is not None:
                    val = manifest_df["actual_inception_time_sec"].iloc[i]
                    if pd.notna(val):
                        event_sample = int(round(float(val) * sampling_rate_hz))
            else:
                event_sample = self.detect_fault_onset_sample(
                    waveforms[i], sampling_rate_hz=sampling_rate_hz
                )

            st, en = self._window_bounds_around_event(event_sample, total_len)
            segments[i] = waveforms[i, st:en]
            start_arr[i] = st
            end_arr[i] = en
            event_arr[i] = event_sample

        return SegmentationOutput(
            X_segments=segments,
            source_indices=src_idx,
            start_samples=start_arr,
            end_samples=end_arr,
            detected_event_samples=event_arr,
        )
