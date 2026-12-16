"""Shared evaluation metrics and reporting schemas for fault classification and localization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from pydantic import BaseModel, Field
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)

from src.dataset.labeling import INDEX_TO_CLASS, OPERATING_CLASS_ORDER
from src.models.baseline.features import WaveformFeatureExtractor


class ClassificationMetricsReport(BaseModel):
    """Comprehensive fault classification evaluation metrics and confusion matrix."""

    model_name: str
    split_name: str
    num_samples: int
    accuracy: float
    balanced_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    class_labels: list[str]
    confusion_matrix: list[list[int]]
    per_class_metrics: dict[str, dict[str, float]]


class RegressionMetricsReport(BaseModel):
    """Fault distance localization evaluation metrics excluding Healthy samples."""

    model_name: str
    split_name: str
    num_total_samples: int
    num_faulted_samples: int
    num_healthy_excluded: int
    healthy_handling_policy: str
    mae_km: float
    rmse_km: float
    median_abs_error_km: float
    max_error_km: float
    mape_pct: float | None = None
    r2_score: float | None = None
    per_fault_class_mae_km: dict[str, float] = Field(default_factory=dict)


def compute_classification_metrics(
    *,
    model_name: str,
    split_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> ClassificationMetricsReport:
    """Compute accuracy, F1, per-class metrics, and 6x6 confusion matrix."""
    labels_idx = list(range(len(OPERATING_CLASS_ORDER)))
    class_labels = [op.value for op in OPERATING_CLASS_ORDER]

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, average="macro", zero_division=0
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx).tolist()

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=class_labels,
        output_dict=True,
        zero_division=0,
    )
    per_class: dict[str, dict[str, float]] = {}
    for cls_name in class_labels:
        entry = report_dict.get(cls_name, {})
        per_class[cls_name] = {
            "precision": round(float(entry.get("precision", 0.0)), 6),
            "recall": round(float(entry.get("recall", 0.0)), 6),
            "f1_score": round(float(entry.get("f1-score", 0.0)), 6),
            "support": int(entry.get("support", 0)),
        }

    return ClassificationMetricsReport(
        model_name=model_name,
        split_name=split_name,
        num_samples=int(len(y_true)),
        accuracy=round(acc, 6),
        balanced_accuracy=round(bal_acc, 6),
        macro_precision=round(float(macro_p), 6),
        macro_recall=round(float(macro_r), 6),
        macro_f1=round(float(macro_f1), 6),
        weighted_f1=round(float(weighted_f1), 6),
        class_labels=class_labels,
        confusion_matrix=cm,
        per_class_metrics=per_class,
    )


def compute_regression_metrics(
    *,
    model_name: str,
    split_name: str,
    y_true_distance_km: np.ndarray,
    y_pred_distance_km: np.ndarray,
    y_class: np.ndarray | None = None,
    healthy_handling_policy: str = "Healthy samples excluded from fault-distance regression and masked as null.",
) -> RegressionMetricsReport:
    """Evaluate fault distance predictions on faulted samples only."""
    n_total = len(y_true_distance_km)
    if y_class is not None:
        is_faulted = (y_class != 0) & (~np.isnan(y_true_distance_km))
    else:
        is_faulted = ~np.isnan(y_true_distance_km)

    n_faulted = int(np.sum(is_faulted))
    n_healthy = n_total - n_faulted
    if n_faulted == 0:
        raise ValueError("Cannot compute fault distance regression metrics with zero faulted samples.")

    y_t = y_true_distance_km[is_faulted].astype(np.float64)
    y_p = y_pred_distance_km[is_faulted].astype(np.float64)

    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    abs_errs = np.abs(y_t - y_p)
    med_ae = float(np.median(abs_errs))
    max_e = float(np.max(abs_errs))
    non_zero = np.abs(y_t) > 1e-6
    mape = float(np.mean(abs_errs[non_zero] / np.abs(y_t[non_zero])) * 100.0) if np.any(non_zero) else None
    r2 = float(r2_score(y_t, y_p)) if n_faulted >= 2 and np.std(y_t) > 1e-9 else None

    per_class_mae: dict[str, float] = {}
    if y_class is not None:
        fault_classes = y_class[is_faulted]
        for cls_idx in sorted(set(int(c) for c in fault_classes.tolist())):
            if cls_idx == 0 or cls_idx not in INDEX_TO_CLASS:
                continue
            mask = fault_classes == cls_idx
            per_class_mae[INDEX_TO_CLASS[cls_idx].value] = round(
                float(np.mean(np.abs(y_t[mask] - y_p[mask]))), 6
            )

    return RegressionMetricsReport(
        model_name=model_name,
        split_name=split_name,
        num_total_samples=n_total,
        num_faulted_samples=n_faulted,
        num_healthy_excluded=n_healthy,
        healthy_handling_policy=healthy_handling_policy,
        mae_km=round(mae, 6),
        rmse_km=round(rmse, 6),
        median_abs_error_km=round(med_ae, 6),
        max_error_km=round(max_e, 6),
        mape_pct=round(mape, 4) if mape is not None else None,
        r2_score=round(r2, 6) if r2 is not None else None,
        per_fault_class_mae_km=per_class_mae,
    )


def filter_faulted_samples(
    X: np.ndarray,
    y_distance_km: np.ndarray,
    y_class: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Select faulted samples (excluding Healthy null distances) and return boolean mask."""
    if y_class is not None:
        mask = (y_class != 0) & (~np.isnan(y_distance_km))
    else:
        mask = ~np.isnan(y_distance_km)
    y_cls_faulted = y_class[mask] if y_class is not None else None
    return X[mask], y_distance_km[mask], y_cls_faulted, mask


def save_baseline_bundle(
    output_dir: Path,
    *,
    estimator: Any,
    feature_extractor: WaveformFeatureExtractor,
    model_config: BaseModel,
) -> Path:
    """Persist fitted sklearn estimator, feature extraction config, and model hyperparameters."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    joblib.dump(estimator, model_path)
    feature_extractor.save_config(output_dir / "feature_config.json")
    with (output_dir / "model_config.json").open("w", encoding="utf-8") as handle:
        json.dump(model_config.model_dump(mode="json"), handle, indent=2)
    return model_path


def load_baseline_bundle(model_dir: Path) -> tuple[Any, WaveformFeatureExtractor, dict[str, Any]]:
    """Load saved sklearn estimator, WaveformFeatureExtractor, and model config dict."""
    estimator = joblib.load(model_dir / "model.joblib")
    extractor = WaveformFeatureExtractor.load_config(model_dir / "feature_config.json")
    with (model_dir / "model_config.json").open("r", encoding="utf-8") as handle:
        raw_cfg = json.load(handle)
    return estimator, extractor, raw_cfg
