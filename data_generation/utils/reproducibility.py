"""Reproducible seeding, config digests, and calibrated sensor measurement noise."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from data_generation.config import OfflineGenerationConfig


def derive_class_seed(base_seed: int, operating_class: str) -> int:
    """Derive a deterministic 31-bit seed per operating class from base_seed."""
    digest = hashlib.sha256(f"{base_seed}:{operating_class.upper()}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def derive_sample_seed(class_seed: int, sample_index: int) -> int:
    """Derive a deterministic 31-bit seed per scenario/sample index."""
    digest = hashlib.sha256(f"{class_seed}:{sample_index}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def config_digest(cfg: OfflineGenerationConfig) -> str:
    """Compute canonical SHA-256 digest of offline generation configuration."""
    payload = json.dumps(cfg.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def apply_calibrated_measurement_noise(
    waveforms_tc: np.ndarray,
    *,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add channel-calibrated AWGN matching target SNR (dB) without altering signal shape."""
    arr = np.asarray(waveforms_tc, dtype=np.float64)
    snr_linear = 10.0 ** (float(snr_db) / 10.0)
    noisy = arr.copy()
    for ch in range(arr.shape[1]):
        sig_power = float(np.mean(np.square(arr[:, ch])))
        if sig_power <= 1e-18:
            continue
        noise_std = np.sqrt(sig_power / snr_linear)
        noisy[:, ch] += rng.normal(0.0, noise_std, size=arr.shape[0])
    return noisy.astype(np.float32)
