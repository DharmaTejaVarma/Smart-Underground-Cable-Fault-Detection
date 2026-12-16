"""Optional discrete wavelet denoising with quantitative raw-vs-denoised evaluation."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from src.core.exceptions import DomainValidationError
from src.simulation.base import CHANNEL_NAMES

# Orthonormal scaling filter coefficients (sum = sqrt(2), norm = 1).
_WAVELET_LOWPASS_FILTERS: dict[str, np.ndarray] = {
    "haar": np.array([1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)], dtype=np.float64),
    "db2": np.array(
        [1.0 + np.sqrt(3.0), 3.0 + np.sqrt(3.0), 3.0 - np.sqrt(3.0), 1.0 - np.sqrt(3.0)],
        dtype=np.float64,
    )
    / (4.0 * np.sqrt(2.0)),
    "db4": np.array(
        [
            0.23037781330885523,
            0.7148465705525415,
            0.6308807679295904,
            -0.02798376941698385,
            -0.18703481171888114,
            0.030841381835986965,
            0.032883011666982945,
            -0.010597401784997278,
        ],
        dtype=np.float64,
    ),
    "sym4": np.array(
        [
            -0.07576571478927333,
            -0.02963552764599851,
            0.49761866763201545,
            0.8037387518059161,
            0.29785779560527736,
            -0.09921954357684722,
            -0.012603967262037833,
            0.0322231006040427,
        ],
        dtype=np.float64,
    ),
}


def _get_filter_pair(wavelet: str) -> tuple[np.ndarray, np.ndarray]:
    h0 = _WAVELET_LOWPASS_FILTERS[wavelet]
    h0 = h0 / np.linalg.norm(h0)
    m = len(h0)
    h1 = np.array([((-1.0) ** k) * h0[m - 1 - k] for k in range(m)], dtype=np.float64)
    return h0, h1


def _dwt_single_level(signal_1d: np.ndarray, h0: np.ndarray, h1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Single-level periodic orthogonal DWT for an even-length 1D signal."""
    length = len(signal_1d)
    m = len(h0)
    half = length // 2
    idx = (2 * np.arange(half)[:, None] + np.arange(m)[None, :]) % length
    windows = signal_1d[idx]
    approx = windows @ h0
    detail = windows @ h1
    return approx, detail


def _idwt_single_level(
    approx: np.ndarray,
    detail: np.ndarray,
    h0: np.ndarray,
    h1: np.ndarray,
) -> np.ndarray:
    """Exact adjoint inverse periodic DWT reconstructing the 1D signal."""
    half = len(approx)
    length = half * 2
    m = len(h0)
    out = np.zeros(length, dtype=np.float64)
    base_positions = 2 * np.arange(half)
    for k in range(m):
        pos = (base_positions + k) % length
        np.add.at(out, pos, h0[k] * approx + h1[k] * detail)
    return out


def _soft_threshold(coeffs: np.ndarray, threshold: float) -> np.ndarray:
    return np.sign(coeffs) * np.maximum(np.abs(coeffs) - threshold, 0.0)


def _hard_threshold(coeffs: np.ndarray, threshold: float) -> np.ndarray:
    return np.where(np.abs(coeffs) >= threshold, coeffs, 0.0)


class WaveletDenoisingConfig(BaseModel):
    """Configuration for optional discrete wavelet denoising (disabled by default)."""

    enabled: bool = False
    wavelet: Literal["haar", "db2", "db4", "sym4"] = "db4"
    level: int = Field(ge=1, le=8, default=3)
    threshold_mode: Literal["soft", "hard"] = "soft"
    threshold_rule: Literal["universal", "bayes_shrink"] = "universal"
    threshold_scale: float = Field(gt=0, default=1.0)


class WaveletDenoiser:
    """Performs optional multi-level DWT shrinkage without mutating raw input waveforms."""

    def __init__(self, config: WaveletDenoisingConfig | None = None) -> None:
        self.config = config or WaveletDenoisingConfig()

    def denoise_1d(self, signal_1d: np.ndarray) -> np.ndarray:
        """Denoise a single 1D signal using multi-level orthogonal wavelet shrinkage."""
        if signal_1d.ndim != 1 or len(signal_1d) < 4:
            raise DomainValidationError("WaveletDenoiser requires a 1D signal of length >= 4.")

        if not self.config.enabled:
            return np.array(signal_1d, dtype=np.float64, copy=True)

        orig_len = len(signal_1d)
        block = 2 ** self.config.level
        pad_len = (block - (orig_len % block)) % block
        padded = (
            np.pad(signal_1d.astype(np.float64), (0, pad_len), mode="symmetric")
            if pad_len > 0
            else signal_1d.astype(np.float64, copy=True)
        )

        h0, h1 = _get_filter_pair(self.config.wavelet)
        details: list[np.ndarray] = []
        current = padded
        for _ in range(self.config.level):
            if len(current) < len(h0):
                break
            approx, detail = _dwt_single_level(current, h0, h1)
            details.append(detail)
            current = approx

        if not details:
            return np.array(signal_1d, dtype=np.float64, copy=True)

        # Estimate noise standard deviation from finest detail subband (Donoho-Johnstone MAD).
        finest = details[0]
        sigma = float(np.median(np.abs(finest)) / 0.6745)
        univ_thresh = sigma * float(np.sqrt(2.0 * np.log(max(2, len(padded))))) * self.config.threshold_scale

        thresh_fn = _soft_threshold if self.config.threshold_mode == "soft" else _hard_threshold
        shrunk_details: list[np.ndarray] = []
        for d in details:
            if self.config.threshold_rule == "bayes_shrink" and sigma > 1e-12:
                var_y = float(np.mean(np.square(d)))
                sigma_x = float(np.sqrt(max(0.0, var_y - sigma * sigma)))
                thresh = ((sigma * sigma) / sigma_x if sigma_x > 1e-12 else float(np.max(np.abs(d)))) * self.config.threshold_scale
            else:
                thresh = univ_thresh
            shrunk_details.append(thresh_fn(d, thresh))

        reconstructed = current
        for d in reversed(shrunk_details):
            reconstructed = _idwt_single_level(reconstructed, d, h0, h1)

        return reconstructed[:orig_len]

    def apply(self, waveforms: np.ndarray) -> np.ndarray:
        """Apply optional wavelet denoising to (T, 6) or (N, T, 6) waveforms."""
        if waveforms.ndim not in (2, 3):
            raise DomainValidationError(
                f"Expected 2D (T, C) or 3D (N, T, C) waveform tensor, got shape {list(waveforms.shape)}."
            )
        if not self.config.enabled:
            return np.array(waveforms, dtype=np.float64, copy=True)

        out = np.empty_like(waveforms, dtype=np.float64)
        if waveforms.ndim == 2:
            for c in range(waveforms.shape[1]):
                out[:, c] = self.denoise_1d(waveforms[:, c])
            return out

        n_samples, _, n_ch = waveforms.shape
        for i in range(n_samples):
            for c in range(n_ch):
                out[i, :, c] = self.denoise_1d(waveforms[i, :, c])
        return out


def evaluate_denoising_effect(
    raw_waveforms: np.ndarray,
    denoised_waveforms: np.ndarray,
    *,
    channel_names: tuple[str, ...] = CHANNEL_NAMES,
) -> dict[str, Any]:
    """Quantify denoising impact relative to raw waveforms so transient attenuation is visible."""
    if raw_waveforms.shape != denoised_waveforms.shape:
        raise DomainValidationError(
            "raw_waveforms and denoised_waveforms must have identical shapes for comparison."
        )
    metrics: dict[str, Any] = {}
    for ch_idx, ch_name in enumerate(channel_names):
        raw_ch = raw_waveforms[..., ch_idx]
        den_ch = denoised_waveforms[..., ch_idx]
        diff = raw_ch - den_ch
        rmse = float(np.sqrt(np.mean(np.square(diff))))
        raw_energy = float(np.sum(np.square(raw_ch)))
        den_energy = float(np.sum(np.square(den_ch)))
        noise_energy = float(np.sum(np.square(diff)))
        raw_peak = float(np.max(np.abs(raw_ch)))
        den_peak = float(np.max(np.abs(den_ch)))
        snr_db = (
            float(10.0 * np.log10(raw_energy / noise_energy))
            if noise_energy > 1e-15 and raw_energy > 0.0
            else None
        )
        metrics[ch_name] = {
            "rmse": round(rmse, 6),
            "snr_db": round(snr_db, 4) if snr_db is not None else None,
            "energy_retained_ratio": round(den_energy / raw_energy, 6) if raw_energy > 0 else 1.0,
            "peak_preservation_ratio": round(den_peak / raw_peak, 6) if raw_peak > 0 else 1.0,
        }
    return metrics
