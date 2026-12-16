"""Statistical, frequency-domain, and three-phase electrical feature extraction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field
from scipy import stats as scipy_stats

from src.core.exceptions import DomainValidationError
from src.simulation.base import CHANNEL_NAMES


class FeatureExtractionConfig(BaseModel):
    """Serializable configuration for baseline tabular feature extraction."""

    sampling_rate_hz: float = Field(gt=0, default=50000.0)
    nominal_frequency_hz: float = Field(gt=0, default=50.0)
    channel_names: tuple[str, ...] = CHANNEL_NAMES
    include_statistical: bool = True
    include_frequency_domain: bool = True
    include_three_phase: bool = True
    fundamental_band_hz: tuple[float, float] = (35.0, 65.0)
    harmonic_band_hz: tuple[float, float] = (65.0, 500.0)
    mid_band_hz: tuple[float, float] = (500.0, 5000.0)
    eps: float = Field(gt=0, default=1e-9)


class WaveformFeatureExtractor:
    """Extracts deterministic tabular features from six-channel waveforms (N, T, 6)."""

    def __init__(self, config: FeatureExtractionConfig | None = None) -> None:
        self.config = config or FeatureExtractionConfig()
        self._feature_names: list[str] | None = None

    @property
    def feature_names(self) -> list[str]:
        """Return ordered feature names matching columns returned by extract_batch."""
        if self._feature_names is None:
            self._feature_names = self._build_feature_names()
        return list(self._feature_names)

    def _build_feature_names(self) -> list[str]:
        cfg = self.config
        names: list[str] = []
        if cfg.include_statistical:
            stat_keys = (
                "mean",
                "std",
                "rms",
                "min",
                "max",
                "peak_abs",
                "peak_to_peak",
                "skewness",
                "kurtosis",
                "crest_factor",
                "zero_crossing_rate",
                "energy",
                "half_window_rms_ratio",
            )
            for ch in cfg.channel_names:
                for key in stat_keys:
                    names.append(f"{ch}_stat_{key}")

        if cfg.include_frequency_domain:
            freq_keys = (
                "fundamental_energy_ratio",
                "harmonic_energy_ratio",
                "mid_band_energy_ratio",
                "high_band_energy_ratio",
                "thd_proxy",
                "spectral_centroid_hz",
                "spectral_bandwidth_hz",
                "spectral_entropy",
                "dominant_freq_hz",
            )
            for ch in cfg.channel_names:
                for key in freq_keys:
                    names.append(f"{ch}_freq_{key}")

        if cfg.include_three_phase:
            names.extend(
                [
                    "three_phase_V0_rms",
                    "three_phase_V0_peak",
                    "three_phase_V0_to_phase_ratio",
                    "three_phase_I0_rms",
                    "three_phase_I0_peak",
                    "three_phase_I0_to_phase_ratio",
                    "three_phase_Vab_rms",
                    "three_phase_Vbc_rms",
                    "three_phase_Vca_rms",
                    "three_phase_V_rms_std",
                    "three_phase_V_min_to_max_ratio",
                    "three_phase_I_rms_std",
                    "three_phase_I_max_to_min_ratio",
                    "three_phase_Za_ohm_proxy",
                    "three_phase_Zb_ohm_proxy",
                    "three_phase_Zc_ohm_proxy",
                    "three_phase_Z_min_ohm_proxy",
                    "three_phase_P_inst_mean",
                    "three_phase_P_inst_std",
                ]
            )
        return names

    def _extract_statistical_features(self, wf: np.ndarray) -> list[float]:
        """Extract per-channel time-domain statistical descriptors for one (T, 6) waveform."""
        eps = self.config.eps
        t_len, n_ch = wf.shape
        half = max(1, t_len // 2)
        feats: list[float] = []

        for c in range(n_ch):
            x = wf[:, c]
            mean_v = float(np.mean(x))
            std_v = float(np.std(x))
            rms_v = float(np.sqrt(np.mean(np.square(x))))
            min_v = float(np.min(x))
            max_v = float(np.max(x))
            peak_v = float(np.max(np.abs(x)))
            ptp_v = max_v - min_v
            if std_v > eps:
                skew_v = float(scipy_stats.skew(x, bias=False))
                kurt_v = float(scipy_stats.kurtosis(x, bias=False))
            else:
                skew_v = 0.0
                kurt_v = 0.0
            crest_v = peak_v / max(rms_v, eps)
            signs = np.signbit(x)
            zcr_v = float(np.mean(signs[1:] != signs[:-1])) if t_len > 1 else 0.0
            energy_v = float(np.mean(np.square(x)))
            rms_pre = float(np.sqrt(np.mean(np.square(x[:half]))))
            rms_post = float(np.sqrt(np.mean(np.square(x[half:]))))
            rms_ratio = rms_post / max(rms_pre, eps)

            feats.extend(
                [
                    mean_v,
                    std_v,
                    rms_v,
                    min_v,
                    max_v,
                    peak_v,
                    ptp_v,
                    skew_v,
                    kurt_v,
                    crest_v,
                    zcr_v,
                    energy_v,
                    rms_ratio,
                ]
            )
        return feats

    def _extract_frequency_features(self, wf: np.ndarray) -> list[float]:
        """Extract FFT spectral band ratios, THD proxy, centroid, bandwidth, and entropy."""
        cfg = self.config
        eps = cfg.eps
        t_len, n_ch = wf.shape
        window = np.hanning(t_len)
        freqs = np.fft.rfftfreq(t_len, d=1.0 / cfg.sampling_rate_hz)

        f_lo, f_hi = cfg.fundamental_band_hz
        h_lo, h_hi = cfg.harmonic_band_hz
        m_lo, m_hi = cfg.mid_band_hz

        fund_mask = (freqs >= f_lo) & (freqs <= f_hi)
        harm_mask = (freqs > h_lo) & (freqs <= h_hi)
        mid_mask = (freqs > m_lo) & (freqs <= m_hi)
        high_mask = freqs > m_hi

        feats: list[float] = []
        for c in range(n_ch):
            x = wf[:, c] - float(np.mean(wf[:, c]))
            spectrum = np.fft.rfft(x * window)
            power = np.square(np.abs(spectrum))
            total_power = float(np.sum(power))

            if total_power <= eps:
                feats.extend([0.0] * 9)
                continue

            fund_p = float(np.sum(power[fund_mask]))
            harm_p = float(np.sum(power[harm_mask]))
            mid_p = float(np.sum(power[mid_mask]))
            high_p = float(np.sum(power[high_mask]))

            fund_ratio = fund_p / total_power
            harm_ratio = harm_p / total_power
            mid_ratio = mid_p / total_power
            high_ratio = high_p / total_power
            thd_proxy = float(np.sqrt(max(0.0, harm_p + mid_p) / max(fund_p, eps)))

            prob = power / total_power
            centroid = float(np.sum(freqs * prob))
            bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * prob)))
            prob_nz = prob[prob > 1e-15]
            entropy = float(-np.sum(prob_nz * np.log2(prob_nz)) / max(1.0, np.log2(len(freqs))))
            dom_freq = float(freqs[int(np.argmax(power))])

            feats.extend(
                [
                    fund_ratio,
                    harm_ratio,
                    mid_ratio,
                    high_ratio,
                    thd_proxy,
                    centroid,
                    bandwidth,
                    entropy,
                    dom_freq,
                ]
            )
        return feats

    def _extract_three_phase_features(self, wf: np.ndarray) -> list[float]:
        """Extract symmetrical zero-sequence, line-to-line, asymmetry, impedance, and power features."""
        eps = self.config.eps
        if wf.shape[1] < 6:
            raise DomainValidationError(
                f"Three-phase feature extraction requires 6 channels (Va..Ic), got {wf.shape[1]}."
            )

        va, vb, vc, ia, ib, ic = (wf[:, k] for k in range(6))

        v0 = (va + vb + vc) / 3.0
        i0 = (ia + ib + ic) / 3.0
        v0_rms = float(np.sqrt(np.mean(np.square(v0))))
        v0_peak = float(np.max(np.abs(v0)))
        i0_rms = float(np.sqrt(np.mean(np.square(i0))))
        i0_peak = float(np.max(np.abs(i0)))

        v_rms = np.array(
            [
                float(np.sqrt(np.mean(np.square(va)))),
                float(np.sqrt(np.mean(np.square(vb)))),
                float(np.sqrt(np.mean(np.square(vc)))),
            ]
        )
        i_rms = np.array(
            [
                float(np.sqrt(np.mean(np.square(ia)))),
                float(np.sqrt(np.mean(np.square(ib)))),
                float(np.sqrt(np.mean(np.square(ic)))),
            ]
        )

        v_mean_rms = float(np.mean(v_rms))
        i_mean_rms = float(np.mean(i_rms))
        v0_ratio = v0_rms / max(v_mean_rms, eps)
        i0_ratio = i0_rms / max(i_mean_rms, eps)

        vab_rms = float(np.sqrt(np.mean(np.square(va - vb))))
        vbc_rms = float(np.sqrt(np.mean(np.square(vb - vc))))
        vca_rms = float(np.sqrt(np.mean(np.square(vc - va))))

        v_std = float(np.std(v_rms))
        v_min_max_ratio = float(np.min(v_rms) / max(float(np.max(v_rms)), eps))
        i_std = float(np.std(i_rms))
        i_max_min_ratio = float(np.max(i_rms) / max(float(np.min(i_rms)), eps))

        z_proxy = v_rms / np.maximum(i_rms, eps)
        z_min = float(np.min(z_proxy))

        p_inst = va * ia + vb * ib + vc * ic
        p_mean = float(np.mean(p_inst))
        p_std = float(np.std(p_inst))

        return [
            v0_rms,
            v0_peak,
            v0_ratio,
            i0_rms,
            i0_peak,
            i0_ratio,
            vab_rms,
            vbc_rms,
            vca_rms,
            v_std,
            v_min_max_ratio,
            i_std,
            i_max_min_ratio,
            float(z_proxy[0]),
            float(z_proxy[1]),
            float(z_proxy[2]),
            z_min,
            p_mean,
            p_std,
        ]

    def extract_single(self, waveform: np.ndarray) -> np.ndarray:
        """Extract feature vector for a single (T, 6) waveform."""
        if waveform.ndim != 2 or waveform.shape[1] != len(self.config.channel_names):
            raise DomainValidationError(
                f"Expected waveform shape (T, {len(self.config.channel_names)}), "
                f"got {list(waveform.shape)}."
            )
        feats: list[float] = []
        if self.config.include_statistical:
            feats.extend(self._extract_statistical_features(waveform))
        if self.config.include_frequency_domain:
            feats.extend(self._extract_frequency_features(waveform))
        if self.config.include_three_phase:
            feats.extend(self._extract_three_phase_features(waveform))

        arr = np.asarray(feats, dtype=np.float64)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    def extract_batch(self, waveforms: np.ndarray) -> np.ndarray:
        """Extract 2D feature matrix (N, F) from 3D waveform tensor (N, T, 6)."""
        if waveforms.ndim != 3 or waveforms.shape[0] == 0:
            raise DomainValidationError(
                f"Expected non-empty 3D waveform tensor (N, T, 6), got {list(waveforms.shape)}."
            )
        rows = [self.extract_single(waveforms[i]) for i in range(waveforms.shape[0])]
        matrix = np.vstack(rows)
        return matrix

    def save_config(self, output_path: Path) -> Path:
        """Persist FeatureExtractionConfig and resolved feature names to JSON."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            **self.config.model_dump(mode="json"),
            "num_features": len(self.feature_names),
            "feature_names": self.feature_names,
        }
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        return output_path

    @classmethod
    def load_config(cls, config_path: Path) -> WaveformFeatureExtractor:
        """Restore a WaveformFeatureExtractor from saved JSON configuration."""
        with config_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        raw.pop("num_features", None)
        raw.pop("feature_names", None)
        return cls(FeatureExtractionConfig.model_validate(raw))
