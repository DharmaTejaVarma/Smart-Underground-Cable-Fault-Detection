"""Comprehensive multi-task evaluation suite for CNN–BiLSTM–SE models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
import torch

from src.dataset.labeling import OPERATING_CLASS_ORDER
from src.dataset.loader import ManagedDatasetBundle
from src.models.baseline.evaluation import (
    ClassificationMetricsReport,
    RegressionMetricsReport,
    compute_classification_metrics,
    compute_regression_metrics,
)
from src.models.deep_learning.losses import (
    HEALTHY_CLASS_INDEX,
    HIGH_R_CLASS_INDEX,
    LossEpochTracker,
    MultiTaskCableFaultLoss,
    derive_multitask_targets,
)
from src.models.deep_learning.multi_task_model import CNNBiLSTMSEModel
from src.models.deep_learning.predict import (
    BatchPredictionResult,
    CableFaultPredictor,
    ChannelStandardizer,
    WaveformSource,
)


class BinaryHeadMetricsReport(BaseModel):
    """Evaluation metrics for binary heads (High-R detection and cable health classification)."""

    head_name: str
    split_name: str
    positive_label: str
    num_samples: int
    num_positive_true: int
    num_positive_pred: int
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix_2x2: list[list[int]]
    roc_auc: float | None = None


class MultiTaskEvaluationReport(BaseModel):
    """Complete evaluation report covering all four heads and localization policies."""

    model_name: str
    split_name: str
    num_samples: int
    loss_metrics: dict[str, float] | None = None
    classification: ClassificationMetricsReport
    localization_oracle_masked: RegressionMetricsReport
    localization_end_to_end: dict[str, Any]
    high_r_detection: BinaryHeadMetricsReport
    cable_health_classification: BinaryHeadMetricsReport
    cable_fault_detection: BinaryHeadMetricsReport


def compute_binary_head_metrics(
    *,
    head_name: str,
    split_name: str,
    positive_label: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> BinaryHeadMetricsReport:
    """Compute Precision, Recall, F1-score, Accuracy, 2x2 confusion matrix, and optional ROC-AUC."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)

    acc = float(accuracy_score(y_t, y_p))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_t, y_p, average="binary", pos_label=1, zero_division=0
    )
    cm = confusion_matrix(y_t, y_p, labels=[0, 1]).tolist()

    auc: float | None = None
    if y_prob is not None and len(np.unique(y_t)) == 2:
        auc = round(float(roc_auc_score(y_t, y_prob)), 6)

    return BinaryHeadMetricsReport(
        head_name=head_name,
        split_name=split_name,
        positive_label=positive_label,
        num_samples=int(len(y_t)),
        num_positive_true=int(np.sum(y_t == 1)),
        num_positive_pred=int(np.sum(y_p == 1)),
        accuracy=round(acc, 6),
        precision=round(float(prec), 6),
        recall=round(float(rec), 6),
        f1_score=round(float(f1), 6),
        confusion_matrix_2x2=cm,
        roc_auc=auc,
    )


def _compute_split_losses(
    predictions: BatchPredictionResult,
    y_class_true: np.ndarray,
    y_distance_true_km: np.ndarray,
    loss_fn: MultiTaskCableFaultLoss,
) -> dict[str, float]:
    """Compute exact sample-weighted multi-task and per-head losses on evaluation predictions."""
    from src.models.deep_learning.multi_task_model import MultiTaskModelOutput

    cls_logits_t = torch.from_numpy(predictions.fault_class_logits).to(dtype=torch.float32)
    dist_t = torch.from_numpy(predictions.distance_km_raw).to(dtype=torch.float32)
    hr_t = torch.from_numpy(predictions.high_r_logit).to(dtype=torch.float32)
    health_t = torch.from_numpy(predictions.cable_health_logit).to(dtype=torch.float32)
    dummy = torch.zeros((len(predictions.sample_ids), 1), dtype=torch.float32)

    out = MultiTaskModelOutput(
        fault_class_logits=cls_logits_t,
        distance_km=dist_t,
        high_r_logit=hr_t,
        cable_health_logit=health_t,
        shared_features=dummy,
        cnn_features=dummy,
        bilstm_features=dummy,
        attention_weights=dummy,
    )
    targets = derive_multitask_targets(
        torch.from_numpy(y_class_true).to(dtype=torch.long),
        torch.from_numpy(y_distance_true_km).to(dtype=torch.float32),
        num_fault_classes=loss_fn.num_fault_classes,
    )
    tracker = LossEpochTracker()
    loss_out = loss_fn(out, targets)
    tracker.update(loss_out, batch_size=len(predictions.sample_ids))
    return tracker.compute()


def calibrate_binary_thresholds(
    val_predictions: BatchPredictionResult,
    y_val_class: np.ndarray,
    *,
    grid_points: int = 86,
) -> dict[str, Any]:
    """Select validation-F1-optimal thresholds for High-R and Cable Health without touching test."""
    y_val = np.asarray(y_val_class, dtype=np.int64)
    y_hr = (y_val == HIGH_R_CLASS_INDEX).astype(np.int64)
    y_hl = (y_val == HEALTHY_CLASS_INDEX).astype(np.int64)
    grid = np.linspace(0.05, 0.90, max(10, grid_points))

    best_hr_thr, best_hr_f1 = 0.5, -1.0
    for thr in grid:
        _, _, f1, _ = precision_recall_fscore_support(
            y_hr,
            (val_predictions.high_r_prob >= thr).astype(np.int64),
            average="binary",
            pos_label=1,
            zero_division=0,
        )
        if float(f1) > best_hr_f1:
            best_hr_f1 = float(f1)
            best_hr_thr = float(thr)

    best_hl_thr, best_hl_f1 = 0.5, -1.0
    for thr in grid:
        _, _, f1, _ = precision_recall_fscore_support(
            y_hl,
            (val_predictions.cable_healthy_prob >= thr).astype(np.int64),
            average="binary",
            pos_label=1,
            zero_division=0,
        )
        if float(f1) > best_hl_f1:
            best_hl_f1 = float(f1)
            best_hl_thr = float(thr)

    return {
        "high_r_threshold": round(best_hr_thr, 4),
        "val_high_r_f1_at_threshold": round(best_hr_f1, 6),
        "health_threshold": round(best_hl_thr, 4),
        "val_health_f1_at_threshold": round(best_hl_f1, 6),
    }


def evaluate_multitask_model(
    model: CNNBiLSTMSEModel,
    bundle: ManagedDatasetBundle,
    *,
    standardizer: ChannelStandardizer | None = None,
    loss_fn: MultiTaskCableFaultLoss | None = None,
    waveform_source: WaveformSource = "auto_processed_first",
    batch_size: int = 64,
    split_name: str = "test",
    model_name: str = "cnn_bilstm_se_multitask",
    high_r_threshold: float | None = None,
    health_threshold: float | None = None,
    save_dir: str | Path | None = None,
) -> tuple[MultiTaskEvaluationReport, BatchPredictionResult]:
    """Evaluate all four output heads on a split bundle and optionally save JSON/CSV artifacts."""
    predictor = CableFaultPredictor(model, standardizer=standardizer)
    preds = predictor.predict_bundle(
        bundle,
        waveform_source=waveform_source,
        batch_size=batch_size,
        high_r_threshold=high_r_threshold,
        health_threshold=health_threshold,
        clamp_distance=True,
    )

    y_cls_true = bundle.y_class.astype(np.int64)
    y_dist_true = bundle.y_distance_km.astype(np.float64)

    loss_metrics = (
        _compute_split_losses(preds, y_cls_true, y_dist_true, loss_fn)
        if loss_fn is not None
        else None
    )

    # 1. Six-class classification (Accuracy, Precision, Recall, F1, 6x6 confusion matrix)
    cls_report = compute_classification_metrics(
        model_name=model_name,
        split_name=split_name,
        y_true=y_cls_true,
        y_pred=preds.predicted_class_index,
    )

    # 2a. Oracle-masked fault distance localization (MAE, RMSE, R2, max error excluding Healthy)
    reg_report = compute_regression_metrics(
        model_name=model_name,
        split_name=split_name,
        y_true_distance_km=y_dist_true,
        y_pred_distance_km=preds.distance_km_raw,
        y_class=y_cls_true,
        healthy_handling_policy=(
            "Healthy samples excluded from distance loss during training and oracle-masked in localization evaluation."
        ),
    )

    # 2b. End-to-end two-stage style distance report (using predicted class Healthy vs Fault)
    true_fault = (y_cls_true != HEALTHY_CLASS_INDEX) & (~np.isnan(y_dist_true))
    pred_fault = preds.predicted_class_index != HEALTHY_CLASS_INDEX
    joint_fault = true_fault & pred_fault
    if np.any(joint_fault):
        e2e_reg = compute_regression_metrics(
            model_name=f"{model_name}_end_to_end",
            split_name=split_name,
            y_true_distance_km=y_dist_true[joint_fault],
            y_pred_distance_km=preds.distance_km_masked[joint_fault],
            y_class=y_cls_true[joint_fault],
            healthy_handling_policy="Evaluated on true faults that were also detected as faults.",
        )
        e2e_summary: dict[str, Any] = {
            "num_true_faults": int(np.sum(true_fault)),
            "num_detected_faults": int(np.sum(joint_fault)),
            "missed_fault_count": int(np.sum(true_fault & (~pred_fault))),
            "false_alarm_on_healthy_count": int(np.sum((~true_fault) & pred_fault)),
            "healthy_vs_fault_detection_accuracy": round(
                float(accuracy_score(true_fault.astype(int), pred_fault.astype(int))), 6
            ),
            "regression_metrics": e2e_reg.model_dump(mode="json"),
        }
    else:
        e2e_summary = {
            "num_true_faults": int(np.sum(true_fault)),
            "num_detected_faults": 0,
            "missed_fault_count": int(np.sum(true_fault)),
            "false_alarm_on_healthy_count": int(np.sum((~true_fault) & pred_fault)),
            "healthy_vs_fault_detection_accuracy": round(
                float(accuracy_score(true_fault.astype(int), pred_fault.astype(int))), 6
            ),
            "regression_metrics": None,
        }

    # 3. Binary High-R detection (class == HIGH_R == 5)
    y_hr_true = (y_cls_true == HIGH_R_CLASS_INDEX).astype(np.int64)
    high_r_report = compute_binary_head_metrics(
        head_name="high_r_detection",
        split_name=split_name,
        positive_label="HIGH_R",
        y_true=y_hr_true,
        y_pred=preds.high_r_pred,
        y_prob=preds.high_r_prob,
    )

    # 4. Binary cable health classification (positive = HEALTHY == 0; plus fault alarm perspective)
    y_healthy_true = (y_cls_true == HEALTHY_CLASS_INDEX).astype(np.int64)
    health_report = compute_binary_head_metrics(
        head_name="cable_health_classification",
        split_name=split_name,
        positive_label="HEALTHY",
        y_true=y_healthy_true,
        y_pred=preds.cable_health_pred,
        y_prob=preds.cable_healthy_prob,
    )
    fault_detect_report = compute_binary_head_metrics(
        head_name="cable_fault_detection",
        split_name=split_name,
        positive_label="FAULTED",
        y_true=(1 - y_healthy_true),
        y_pred=(1 - preds.cable_health_pred),
        y_prob=preds.cable_faulted_prob,
    )

    report = MultiTaskEvaluationReport(
        model_name=model_name,
        split_name=split_name,
        num_samples=int(len(bundle.sample_ids)),
        loss_metrics=loss_metrics,
        classification=cls_report,
        localization_oracle_masked=reg_report,
        localization_end_to_end=e2e_summary,
        high_r_detection=high_r_report,
        cable_health_classification=health_report,
        cable_fault_detection=fault_detect_report,
    )

    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / f"{split_name}_evaluation.json").open("w", encoding="utf-8") as handle:
            json.dump(report.model_dump(mode="json"), handle, indent=2)

        class_labels = [op.value for op in OPERATING_CLASS_ORDER]
        pd.DataFrame(
            cls_report.confusion_matrix,
            index=class_labels,
            columns=class_labels,
        ).to_csv(out_dir / f"confusion_matrix_{split_name}.csv")

        preds.save(
            out_dir / f"{split_name}_predictions.csv",
            y_class_true=y_cls_true,
            y_distance_true_km=y_dist_true,
        )

    return report, preds
