"""Random Forest baseline regressor for fault distance localization (km)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestRegressor

from src.core.exceptions import DomainValidationError
from src.models.baseline.evaluation import (
    RegressionMetricsReport,
    compute_regression_metrics,
    filter_faulted_samples,
    load_baseline_bundle,
    save_baseline_bundle,
)
from src.models.baseline.features import (
    FeatureExtractionConfig,
    WaveformFeatureExtractor,
)


class RandomForestRegressorConfig(BaseModel):
    """Hyperparameters and feature config for Random Forest distance estimation."""

    n_estimators: int = Field(ge=10, default=200)
    max_depth: int | None = Field(default=None, ge=1)
    min_samples_split: int = Field(ge=2, default=2)
    min_samples_leaf: int = Field(ge=1, default=1)
    cable_length_km: float = Field(gt=0.0, default=10.0)
    random_state: int = Field(ge=0, default=42)
    n_jobs: int = -1
    feature_config: FeatureExtractionConfig = Field(default_factory=FeatureExtractionConfig)


class RandomForestDistanceRegressor:
    """Predicts fault distance (km) on faulted cables while masking Healthy samples as null."""

    MODEL_NAME = "rf_distance_regressor"

    def __init__(self, config: RandomForestRegressorConfig | None = None) -> None:
        self.config = config or RandomForestRegressorConfig()
        self.feature_extractor = WaveformFeatureExtractor(self.config.feature_config)
        self.estimator = RandomForestRegressor(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            min_samples_split=self.config.min_samples_split,
            min_samples_leaf=self.config.min_samples_leaf,
            random_state=self.config.random_state,
            n_jobs=self.config.n_jobs,
        )
        self._is_fitted = False

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            raise DomainValidationError("RandomForestDistanceRegressor must be fitted before inference.")

    def fit_from_features(
        self,
        X_features: np.ndarray,
        y_distance_km: np.ndarray,
        *,
        y_class: np.ndarray | None = None,
    ) -> RandomForestDistanceRegressor:
        """Fit RandomForestRegressor strictly on faulted samples (excluding Healthy null distances)."""
        if len(X_features) == 0 or len(X_features) != len(y_distance_km):
            raise DomainValidationError("Invalid training feature/distance dimensions for RF regressor.")

        x_faulted, y_faulted, _, _ = filter_faulted_samples(X_features, y_distance_km, y_class)
        if len(x_faulted) == 0:
            raise DomainValidationError(
                "Cannot fit RandomForestDistanceRegressor: zero faulted samples in training split."
            )

        self.estimator.fit(x_faulted, y_faulted)
        self._is_fitted = True
        return self

    def fit(
        self,
        X_waveforms: np.ndarray,
        y_distance_km: np.ndarray,
        *,
        y_class: np.ndarray | None = None,
    ) -> RandomForestDistanceRegressor:
        """Extract features and fit regressor on faulted training samples only."""
        features = self.feature_extractor.extract_batch(X_waveforms)
        return self.fit_from_features(features, y_distance_km, y_class=y_class)

    def predict_from_features(
        self,
        X_features: np.ndarray,
        *,
        predicted_classes: np.ndarray | None = None,
        is_healthy_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict distance (km); returns np.nan (null) for samples flagged Healthy."""
        self._require_fitted()
        raw_preds = np.asarray(self.estimator.predict(X_features), dtype=np.float64)
        preds = np.clip(raw_preds, 0.0, self.config.cable_length_km)

        if predicted_classes is not None:
            healthy_mask = np.asarray(predicted_classes) == 0
            preds[healthy_mask] = np.nan
        if is_healthy_mask is not None:
            preds[np.asarray(is_healthy_mask, dtype=bool)] = np.nan
        return preds

    def predict(
        self,
        X_waveforms: np.ndarray,
        *,
        predicted_classes: np.ndarray | None = None,
        is_healthy_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Extract features and predict fault distance (km), masking Healthy samples as NaN."""
        features = self.feature_extractor.extract_batch(X_waveforms)
        return self.predict_from_features(
            features,
            predicted_classes=predicted_classes,
            is_healthy_mask=is_healthy_mask,
        )

    def evaluate_from_features(
        self,
        X_features: np.ndarray,
        y_true_distance_km: np.ndarray,
        *,
        y_class: np.ndarray | None = None,
        split_name: str = "test",
    ) -> tuple[np.ndarray, RegressionMetricsReport]:
        """Predict (masking Healthy samples as NaN) and evaluate fault-distance accuracy."""
        is_healthy = (y_class == 0) if y_class is not None else np.isnan(y_true_distance_km)
        y_pred = self.predict_from_features(X_features, is_healthy_mask=is_healthy)
        report = compute_regression_metrics(
            model_name=self.MODEL_NAME,
            split_name=split_name,
            y_true_distance_km=y_true_distance_km,
            y_pred_distance_km=y_pred,
            y_class=y_class,
        )
        return y_pred, report

    def evaluate(
        self,
        X_waveforms: np.ndarray,
        y_true_distance_km: np.ndarray,
        *,
        y_class: np.ndarray | None = None,
        split_name: str = "test",
    ) -> tuple[np.ndarray, RegressionMetricsReport]:
        """Extract features, mask Healthy samples, and evaluate distance localization."""
        features = self.feature_extractor.extract_batch(X_waveforms)
        return self.evaluate_from_features(
            features,
            y_true_distance_km,
            y_class=y_class,
            split_name=split_name,
        )

    def evaluate_with_classifier_mask(
        self,
        X_features: np.ndarray,
        y_true_distance_km: np.ndarray,
        y_true_class: np.ndarray,
        y_pred_class: np.ndarray,
        *,
        split_name: str = "test",
    ) -> dict[str, Any]:
        """Evaluate two-stage localization where classifier decides Healthy vs faulted samples."""
        preds = self.predict_from_features(X_features, predicted_classes=y_pred_class)
        true_healthy = y_true_class == 0
        pred_healthy = y_pred_class == 0

        correctly_masked_healthy = int(np.sum(true_healthy & pred_healthy))
        false_alarm_healthy = int(np.sum(true_healthy & (~pred_healthy)))
        missed_fault_as_healthy = int(np.sum((~true_healthy) & pred_healthy))

        both_faulted = (~true_healthy) & (~pred_healthy) & (~np.isnan(y_true_distance_km))
        if int(np.sum(both_faulted)) > 0:
            errs = np.abs(y_true_distance_km[both_faulted] - preds[both_faulted])
            detected_mae_km = round(float(np.mean(errs)), 6)
            detected_rmse_km = round(float(np.sqrt(np.mean(np.square(errs)))), 6)
        else:
            detected_mae_km = None
            detected_rmse_km = None

        return {
            "split_name": split_name,
            "total_samples": int(len(y_true_class)),
            "true_healthy_count": int(np.sum(true_healthy)),
            "healthy_masked_as_null_count": correctly_masked_healthy,
            "healthy_false_fault_distance_count": false_alarm_healthy,
            "faulted_missed_as_healthy_count": missed_fault_as_healthy,
            "detected_faults_evaluated": int(np.sum(both_faulted)),
            "detected_faults_mae_km": detected_mae_km,
            "detected_faults_rmse_km": detected_rmse_km,
            "predictions_km": preds,
        }

    def save(self, output_dir: Path) -> Path:
        """Save fitted regressor, feature extraction config, and hyperparameters."""
        self._require_fitted()
        return save_baseline_bundle(
            output_dir,
            estimator=self.estimator,
            feature_extractor=self.feature_extractor,
            model_config=self.config,
        )

    @classmethod
    def load(cls, model_dir: Path) -> RandomForestDistanceRegressor:
        """Load a persisted RandomForestDistanceRegressor from disk."""
        estimator, extractor, raw_cfg = load_baseline_bundle(model_dir)
        cfg = RandomForestRegressorConfig.model_validate(raw_cfg)
        instance = cls(cfg)
        instance.estimator = estimator
        instance.feature_extractor = extractor
        instance._is_fitted = True
        return instance
