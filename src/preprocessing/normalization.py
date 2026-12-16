"""Leakage-free waveform normalization fit strictly on training data."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from src.core.exceptions import DomainValidationError
from src.simulation.base import CHANNEL_NAMES


class NormalizationConfig(BaseModel):
    """Configuration for scaling six-channel electrical waveforms."""

    method: Literal["z_score", "min_max", "robust", "none"] = "z_score"
    scope: Literal["per_channel", "global"] = "per_channel"
    eps: float = Field(gt=0, default=1e-8)


class FittedNormalizationParams(BaseModel):
    """Serializable scaler statistics fitted exclusively on the training split."""

    method: Literal["z_score", "min_max", "robust", "none"]
    scope: Literal["per_channel", "global"]
    fit_split: Literal["train"] = "train"
    channel_names: list[str]
    num_fit_samples: int
    center: list[float]
    scale: list[float]
    eps: float
    fitted_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class WaveformNormalizer:
    """Fits scaling statistics strictly on training data and transforms all splits cleanly."""

    def __init__(self, config: NormalizationConfig | None = None) -> None:
        self.config = config or NormalizationConfig()
        self.params: FittedNormalizationParams | None = None

    def fit(
        self,
        X_train: np.ndarray,
        *,
        split_name: str = "train",
        channel_names: tuple[str, ...] = CHANNEL_NAMES,
    ) -> WaveformNormalizer:
        """Fit normalization parameters on training waveforms only."""
        normalized_split = split_name.strip().lower()
        if normalized_split != "train":
            raise DomainValidationError(
                f"Data leakage prevented: normalization parameters can only be fit on 'train' data, "
                f"not '{split_name}'.",
                details={"split_name": split_name},
            )
        if X_train.ndim != 3 or X_train.shape[0] == 0:
            raise DomainValidationError(
                f"Expected non-empty 3D tensor (N, T, C) for normalizer fitting, got {list(X_train.shape)}."
            )
        if not np.all(np.isfinite(X_train)):
            raise DomainValidationError("Cannot fit normalizer on waveforms containing NaN or Inf.")

        cfg = self.config
        n_ch = X_train.shape[2]
        axes = (0, 1) if cfg.scope == "per_channel" else (0, 1, 2)

        if cfg.method == "none":
            center = [0.0] * (n_ch if cfg.scope == "per_channel" else 1)
            scale = [1.0] * (n_ch if cfg.scope == "per_channel" else 1)
        elif cfg.method == "z_score":
            c_arr = np.mean(X_train, axis=axes)
            s_arr = np.std(X_train, axis=axes)
            s_arr = np.where(s_arr < cfg.eps, 1.0, s_arr)
            center = np.atleast_1d(c_arr).astype(float).tolist()
            scale = np.atleast_1d(s_arr).astype(float).tolist()
        elif cfg.method == "min_max":
            lo = np.min(X_train, axis=axes)
            hi = np.max(X_train, axis=axes)
            rng = hi - lo
            rng = np.where(rng < cfg.eps, 1.0, rng)
            center = np.atleast_1d(lo).astype(float).tolist()
            scale = np.atleast_1d(rng).astype(float).tolist()
        elif cfg.method == "robust":
            med = np.median(X_train, axis=axes)
            q75 = np.percentile(X_train, 75, axis=axes)
            q25 = np.percentile(X_train, 25, axis=axes)
            iqr = q75 - q25
            iqr = np.where(iqr < cfg.eps, 1.0, iqr)
            center = np.atleast_1d(med).astype(float).tolist()
            scale = np.atleast_1d(iqr).astype(float).tolist()
        else:  # pragma: no cover
            raise DomainValidationError(f"Unsupported normalization method: {cfg.method}")

        self.params = FittedNormalizationParams(
            method=cfg.method,
            scope=cfg.scope,
            fit_split="train",
            channel_names=list(channel_names[:n_ch]),
            num_fit_samples=int(X_train.shape[0]),
            center=center,
            scale=scale,
            eps=cfg.eps,
        )
        return self

    def _require_fitted(self) -> FittedNormalizationParams:
        if self.params is None:
            raise DomainValidationError("WaveformNormalizer must be fit on training data before transform.")
        return self.params

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply fitted training statistics to (T, C) or (N, T, C) waveforms without mutation."""
        params = self._require_fitted()
        if X.ndim not in (2, 3):
            raise DomainValidationError(
                f"Expected 2D or 3D waveform tensor for transform, got shape {list(X.shape)}."
            )
        if params.method == "none":
            return np.array(X, dtype=np.float64, copy=True)

        center = np.asarray(params.center, dtype=np.float64)
        scale = np.asarray(params.scale, dtype=np.float64)
        if params.scope == "per_channel":
            if X.shape[-1] != len(center):
                raise DomainValidationError(
                    f"Channel count mismatch: expected {len(center)}, got {X.shape[-1]}."
                )
        return (np.asarray(X, dtype=np.float64) - center) / scale

    def fit_transform(
        self,
        X_train: np.ndarray,
        *,
        split_name: str = "train",
        channel_names: tuple[str, ...] = CHANNEL_NAMES,
    ) -> np.ndarray:
        """Fit on training split and return transformed training tensor."""
        self.fit(X_train, split_name=split_name, channel_names=channel_names)
        return self.transform(X_train)

    def inverse_transform(self, X_norm: np.ndarray) -> np.ndarray:
        """Invert normalization back to physical Volts and Amperes."""
        params = self._require_fitted()
        if params.method == "none":
            return np.array(X_norm, dtype=np.float64, copy=True)
        center = np.asarray(params.center, dtype=np.float64)
        scale = np.asarray(params.scale, dtype=np.float64)
        return np.asarray(X_norm, dtype=np.float64) * scale + center

    def save(self, output_path: Path) -> Path:
        """Persist fitted normalization parameters to JSON."""
        params = self._require_fitted()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(params.model_dump(mode="json"), handle, indent=2)
        return output_path

    @classmethod
    def load(cls, params_path: Path) -> WaveformNormalizer:
        """Reload a previously fitted WaveformNormalizer from JSON."""
        with params_path.open("r", encoding="utf-8") as handle:
            params = FittedNormalizationParams.model_validate(json.load(handle))
        normalizer = cls(
            NormalizationConfig(method=params.method, scope=params.scope, eps=params.eps)
        )
        normalizer.params = params
        return normalizer
