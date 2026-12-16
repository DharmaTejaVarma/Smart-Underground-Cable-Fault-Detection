"""Support Vector Machine (SVM) baseline classifier for fault detection."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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


class SVMFaultClassifierConfig(BaseModel):
    """Hyperparameters and feature config for scaled SVM fault classification."""

    kernel: Literal["rbf", "linear", "poly", "sigmoid"] = "rbf"
    c: float = Field(gt=0.0, default=10.0)
    gamma: Literal["scale", "auto"] | float = "scale"
    class_weight: Literal["balanced"] | None = "balanced"
    probability: bool = True
    random_state: int = Field(ge=0, default=42)
    feature_config: FeatureExtractionConfig = Field(default_factory=FeatureExtractionConfig)


class SVMFaultClassifier:
    """Six-class SVM classifier with StandardScaler fit strictly on training features."""

    MODEL_NAME = "svm_classifier"

    def __init__(self, config: SVMFaultClassifierConfig | None = None) -> None:
        self.config = config or SVMFaultClassifierConfig()
        self.feature_extractor = WaveformFeatureExtractor(self.config.feature_config)
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svm",
                    SVC(
                        C=self.config.c,
                        kernel=self.config.kernel,
                        gamma=self.config.gamma,
                        class_weight=self.config.class_weight,
                        probability=self.config.probability,
                        random_state=self.config.random_state,
                    ),
                ),
            ]
        )
        self._is_fitted = False

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            raise DomainValidationError("SVMFaultClassifier must be fitted before inference.")

    def fit_from_features(self, X_features: np.ndarray, y_class: np.ndarray) -> SVMFaultClassifier:
        """Fit StandardScaler and SVC strictly on training features."""
        if len(X_features) == 0 or len(X_features) != len(y_class):
            raise DomainValidationError("Invalid training feature/label dimensions for SVM.")
        self.pipeline.fit(X_features, y_class)
        self._is_fitted = True
        return self

    def fit(self, X_waveforms: np.ndarray, y_class: np.ndarray) -> SVMFaultClassifier:
        """Extract features from training waveforms and fit scaled SVM."""
        features = self.feature_extractor.extract_batch(X_waveforms)
        return self.fit_from_features(features, y_class)

    def predict_from_features(self, X_features: np.ndarray) -> np.ndarray:
        """Predict operating class indices from extracted features."""
        self._require_fitted()
        return np.asarray(self.pipeline.predict(X_features), dtype=np.int64)

    def predict(self, X_waveforms: np.ndarray) -> np.ndarray:
        """Extract features and predict operating class indices."""
        features = self.feature_extractor.extract_batch(X_waveforms)
        return self.predict_from_features(features)

    def predict_proba(self, X_waveforms: np.ndarray) -> np.ndarray:
        """Return class probability predictions for six-channel waveforms."""
        self._require_fitted()
        if not self.config.probability:
            raise DomainValidationError("SVM classifier was configured with probability=False.")
        features = self.feature_extractor.extract_batch(X_waveforms)
        return np.asarray(self.pipeline.predict_proba(features), dtype=np.float64)

    def evaluate_from_features(
        self,
        X_features: np.ndarray,
        y_true: np.ndarray,
        *,
        split_name: str = "test",
    ) -> tuple[np.ndarray, ClassificationMetricsReport]:
        """Predict and evaluate SVM classification performance from pre-extracted features."""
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
        """Extract features, predict, and evaluate SVM performance."""
        features = self.feature_extractor.extract_batch(X_waveforms)
        return self.evaluate_from_features(features, y_true, split_name=split_name)

    def save(self, output_dir: Path) -> Path:
        """Save fitted SVM pipeline, feature extraction config, and hyperparameters."""
        self._require_fitted()
        return save_baseline_bundle(
            output_dir,
            estimator=self.pipeline,
            feature_extractor=self.feature_extractor,
            model_config=self.config,
        )

    @classmethod
    def load(cls, model_dir: Path) -> SVMFaultClassifier:
        """Load a persisted SVMFaultClassifier from disk."""
        pipeline, extractor, raw_cfg = load_baseline_bundle(model_dir)
        cfg = SVMFaultClassifierConfig.model_validate(raw_cfg)
        instance = cls(cfg)
        instance.pipeline = pipeline
        instance.feature_extractor = extractor
        instance._is_fitted = True
        return instance
