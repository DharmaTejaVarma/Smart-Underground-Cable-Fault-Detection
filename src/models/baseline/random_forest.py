"""Random Forest baseline classifier for six-class underground cable fault detection."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestClassifier

from src.core.exceptions import DomainValidationError
from src.models.baseline.evaluation import (
    ClassificationMetricsReport,
    compute_classification_metrics,
    load_baseline_bundle,
    save_baseline_bundle,
)
from src.models.baseline.features import (
    FeatureExtractionConfig,
    WaveformFeatureExtractor,
)


class RandomForestClassifierConfig(BaseModel):
    """Hyperparameters and feature config for Random Forest fault classification."""

    n_estimators: int = Field(ge=10, default=200)
    max_depth: int | None = Field(default=None, ge=1)
    min_samples_split: int = Field(ge=2, default=2)
    min_samples_leaf: int = Field(ge=1, default=1)
    class_weight: Literal["balanced", "balanced_subsample"] | None = "balanced"
    random_state: int = Field(ge=0, default=42)
    n_jobs: int = -1
    feature_config: FeatureExtractionConfig = Field(default_factory=FeatureExtractionConfig)


class RandomForestFaultClassifier:
    """Six-class Random Forest fault classifier operating on extracted waveform features."""

    MODEL_NAME = "random_forest_classifier"

    def __init__(self, config: RandomForestClassifierConfig | None = None) -> None:
        self.config = config or RandomForestClassifierConfig()
        self.feature_extractor = WaveformFeatureExtractor(self.config.feature_config)
        self.estimator = RandomForestClassifier(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            min_samples_split=self.config.min_samples_split,
            min_samples_leaf=self.config.min_samples_leaf,
            class_weight=self.config.class_weight,
            random_state=self.config.random_state,
            n_jobs=self.config.n_jobs,
        )
        self._is_fitted = False

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            raise DomainValidationError("RandomForestFaultClassifier must be fitted before inference.")

    def fit_from_features(
        self,
        X_features: np.ndarray,
        y_class: np.ndarray,
    ) -> RandomForestFaultClassifier:
        """Fit Random Forest classifier directly on pre-extracted training features."""
        if len(X_features) == 0 or len(X_features) != len(y_class):
            raise DomainValidationError("Invalid training feature/label dimensions for RandomForest.")
        self.estimator.fit(X_features, y_class)
        self._is_fitted = True
        return self

    def fit(self, X_waveforms: np.ndarray, y_class: np.ndarray) -> RandomForestFaultClassifier:
        """Extract features from training waveforms and fit Random Forest classifier."""
        features = self.feature_extractor.extract_batch(X_waveforms)
        return self.fit_from_features(features, y_class)

    def predict_from_features(self, X_features: np.ndarray) -> np.ndarray:
        """Predict operating class indices from extracted features."""
        self._require_fitted()
        return np.asarray(self.estimator.predict(X_features), dtype=np.int64)

    def predict(self, X_waveforms: np.ndarray) -> np.ndarray:
        """Extract features and predict operating class indices."""
        features = self.feature_extractor.extract_batch(X_waveforms)
        return self.predict_from_features(features)

    def predict_proba(self, X_waveforms: np.ndarray) -> np.ndarray:
        """Return class probability predictions for six-channel waveforms."""
        self._require_fitted()
        features = self.feature_extractor.extract_batch(X_waveforms)
        return np.asarray(self.estimator.predict_proba(features), dtype=np.float64)

    def evaluate_from_features(
        self,
        X_features: np.ndarray,
        y_true: np.ndarray,
        *,
        split_name: str = "test",
    ) -> tuple[np.ndarray, ClassificationMetricsReport]:
        """Predict and compute full classification metrics from pre-extracted features."""
        y_pred = self.predict_from_features(X_features)
        report = compute_classification_metrics(
            model_name=self.MODEL_NAME,
            split_name=split_name,
            y_true=y_true,
            y_pred=y_pred,
        )
        return y_pred, report

    def evaluate(
        self,
        X_waveforms: np.ndarray,
        y_true: np.ndarray,
        *,
        split_name: str = "test",
    ) -> tuple[np.ndarray, ClassificationMetricsReport]:
        """Extract features, predict, and evaluate classification performance."""
        features = self.feature_extractor.extract_batch(X_waveforms)
        return self.evaluate_from_features(features, y_true, split_name=split_name)

    def top_feature_importances(self, top_k: int = 15) -> list[dict[str, float | str]]:
        """Return the top-k most important named features."""
        self._require_fitted()
        names = self.feature_extractor.feature_names
        importances = self.estimator.feature_importances_
        pairs = sorted(
            zip(names, importances, strict=True),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        return [
            {"feature": name, "importance": round(float(score), 6)}
            for name, score in pairs[:top_k]
        ]

    def save(self, output_dir: Path) -> Path:
        """Save fitted model, feature extraction config, and hyperparameters."""
        self._require_fitted()
        return save_baseline_bundle(
            output_dir,
            estimator=self.estimator,
            feature_extractor=self.feature_extractor,
            model_config=self.config,
        )

    @classmethod
    def load(cls, model_dir: Path) -> RandomForestFaultClassifier:
        """Load a persisted RandomForestFaultClassifier from disk."""
        estimator, extractor, raw_cfg = load_baseline_bundle(model_dir)
        cfg = RandomForestClassifierConfig.model_validate(raw_cfg)
        instance = cls(cfg)
        instance.estimator = estimator
        instance.feature_extractor = extractor
        instance._is_fitted = True
        return instance
