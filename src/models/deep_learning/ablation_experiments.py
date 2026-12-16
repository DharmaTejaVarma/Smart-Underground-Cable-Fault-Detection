"""Reproducible Phase 4-11 experiment, ablation, calibration, and reporting CLI."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

# Ensure torch initializes before numpy/matplotlib on Windows.
import torch  # noqa: E402

torch.set_num_threads(min(8, max(1, os.cpu_count() or 4)))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from src.core.config import get_settings  # noqa: E402
from src.core.logging import setup_logging  # noqa: E402
from src.dataset.labeling import OPERATING_CLASS_ORDER  # noqa: E402
from src.db.models import ModelArtifact  # noqa: E402
from src.db.repositories import ModelArtifactRepository  # noqa: E402
from src.db.session import create_session_factory, create_sqlite_engine, init_db  # noqa: E402
from src.models.deep_learning.evaluate import (  # noqa: E402
    calibrate_binary_thresholds,
    compute_binary_head_metrics,
    evaluate_multitask_model,
)
from src.models.deep_learning.losses import (  # noqa: E402
    HEALTHY_CLASS_INDEX,
    HIGH_R_CLASS_INDEX,
    MultiTaskLossConfig,
)
from src.models.deep_learning.multi_task_model import MultiTaskModelConfig  # noqa: E402
from src.models.deep_learning.predict import load_model_checkpoint, save_model_checkpoint  # noqa: E402
from src.models.deep_learning.train import (  # noqa: E402
    MultiTaskTrainer,
    MultiTaskTrainingConfig,
    load_approved_splits,
)


def _base_upgraded_model_config(
    *,
    use_cnn: bool = True,
    use_bilstm: bool = True,
    use_se_attention: bool = True,
    use_auxiliary_heads: bool = True,
) -> MultiTaskModelConfig:
    return MultiTaskModelConfig(
        sequence_length=2048,
        use_cnn=use_cnn,
        use_bilstm=use_bilstm,
        use_se_attention=use_se_attention,
        use_auxiliary_heads=use_auxiliary_heads,
        cnn_channels=(32, 64, 128),
        cnn_kernel_sizes=(7, 5, 3),
        cnn_pool_size=4,
        use_physics_channels=True,
        cnn_pooling_mode="multi_segment",
        use_spectral_summary=True,
        sampling_rate_hz=50000.0,
        bilstm_hidden_dim=64,
        bilstm_num_layers=2,
        bilstm_normalize_input=False,
        bilstm_input_projection_dim=48,
        bilstm_pooling="multi_segment",
        bilstm_downsample_stride=16,
        se_reduction_ratio=8,
        fusion_dim=256,
        head_hidden_dim=128,
        dropout_rate=0.15,
    )


def _base_loss_config(
    *,
    cls_w: float = 2.5,
    loc_w: float = 2.0,
    hr_w: float = 0.75,
    hl_w: float = 0.75,
    hr_pos_w: float = 3.0,
    hl_pos_w: float = 3.0,
    focal_gamma: float = 0.0,
) -> MultiTaskLossConfig:
    return MultiTaskLossConfig(
        classification_weight=cls_w,
        localization_weight=loc_w,
        high_r_weight=hr_w,
        health_weight=hl_w,
        distance_loss_type="smooth_l1",
        huber_beta=0.4,
        label_smoothing=0.01,
        focal_gamma=focal_gamma,
        high_r_pos_weight=hr_pos_w,
        health_pos_weight=hl_pos_w,
    )


def _run_ablation_variant(
    name: str,
    *,
    use_cnn: bool,
    use_bilstm: bool,
    use_se_attention: bool,
    use_auxiliary_heads: bool,
    epochs: int = 12,
    batch_size: int = 192,
    learning_rate: float = 2.8e-3,
    out_root: Path,
    splits: dict[str, Any],
) -> dict[str, Any]:
    trainer = MultiTaskTrainer()
    mcfg = _base_upgraded_model_config(
        use_cnn=use_cnn,
        use_bilstm=use_bilstm,
        use_se_attention=use_se_attention,
        use_auxiliary_heads=use_auxiliary_heads,
    )
    lcfg = _base_loss_config(
        hr_w=0.75 if use_auxiliary_heads else 0.0,
        hl_w=0.75 if use_auxiliary_heads else 0.0,
    )
    tcfg = MultiTaskTrainingConfig(
        experiment_name=name,
        waveform_source="raw",
        standardize_inputs=True,
        symmetric_channel_scaling=True,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=1.0e-4,
        early_stopping_patience=max(8, epochs),
        monitor_metric="val_total_loss",
        lr_scheduler_type="cosine",
        enable_tensorboard=False,
        evaluate_test_after_training=False,
        model_config_override=mcfg,
        loss_config=lcfg,
        random_seed=42,
    )

    t0 = time.perf_counter()

    def _cb(rec: Any) -> None:
        print(
            f"[{name}] Ep {rec.epoch:2d}/{epochs} | val_loss={rec.val_total_loss:.3f} "
            f"| acc={rec.val_accuracy:.4f} F1={rec.val_macro_f1:.4f} MAE={rec.val_distance_mae_km:.3f}km"
            f"{' *BEST*' if rec.is_best_epoch else ''}",
            flush=True,
        )

    rep = trainer.run(splits, config=tcfg, output_root=out_root, progress_callback=_cb)
    dt = time.perf_counter() - t0
    print(f"Finished {name} in {dt:.1f}s -> best_ep={rep.best_epoch}", flush=True)
    return {
        "name": name,
        "elapsed_sec": round(dt, 1),
        "best_epoch": rep.best_epoch,
        "checkpoint": str(rep.saved_paths["best_checkpoint_pt"]),
    }


def _plot_2x2_cm(cm: list[list[int]], labels: tuple[str, str], title: str, out_path: Path) -> None:
    arr = np.asarray(cm, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    im = ax.imshow(arr, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=list(labels),
        yticklabels=list(labels),
        xlabel="Predicted",
        ylabel="Actual",
        title=title,
    )
    thresh = arr.max() / 2.0 if arr.size else 0.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(int(arr[i, j])),
                ha="center",
                va="center",
                color="white" if arr[i, j] > thresh else "black",
                fontsize=11,
                fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_phase11_suite(
    *,
    final_ckpt_path: Path,
    baseline_summary_path: Path,
    ablation_roots: list[Path],
    reports_dir: Path,
    splits: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate all ablations & final model cleanly on held-out test set and render all 12 reports."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    val_b = splits["val"]
    test_b = splits["test"]
    y_test_cls = test_b.y_class.astype(np.int64)
    y_test_dist = test_b.y_distance_km.astype(np.float64)

    # 1. Load preserved original baseline + RF/SVM benchmark summary
    base_doc = json.loads(baseline_summary_path.read_text(encoding="utf-8"))

    # 2. Load final optimized model, calibrate strictly on validation split, save into checkpoint
    final_pred = load_model_checkpoint(final_ckpt_path, device="cpu")
    _, val_preds = evaluate_multitask_model(
        final_pred.model,
        val_b,
        standardizer=final_pred.standardizer,
        loss_fn=final_pred.model.build_loss_fn(),
        waveform_source="raw",
        batch_size=128,
        split_name="val",
        model_name="cnn_bilstm_se_optimized",
    )
    cal = calibrate_binary_thresholds(val_preds, val_b.y_class)
    hr_thr = float(cal["high_r_threshold"])
    hl_thr = float(cal["health_threshold"])

    # Update checkpoint metadata with calibrated validation thresholds
    raw_payload = torch.load(final_ckpt_path, map_location="cpu", weights_only=False)
    raw_payload["high_r_threshold"] = hr_thr
    raw_payload["health_threshold"] = hl_thr
    torch.save(raw_payload, final_ckpt_path)

    # Evaluate final model on held-out test set at BOTH default (0.50) and validation-tuned thresholds
    test_default, test_preds_default = evaluate_multitask_model(
        final_pred.model,
        test_b,
        standardizer=final_pred.standardizer,
        loss_fn=final_pred.model.build_loss_fn(),
        waveform_source="raw",
        batch_size=128,
        split_name="test",
        model_name="cnn_bilstm_se_optimized",
        high_r_threshold=0.50,
        health_threshold=0.50,
    )
    test_cal, test_preds_cal = evaluate_multitask_model(
        final_pred.model,
        test_b,
        standardizer=final_pred.standardizer,
        loss_fn=final_pred.model.build_loss_fn(),
        waveform_source="raw",
        batch_size=128,
        split_name="test",
        model_name="cnn_bilstm_se_optimized",
        high_r_threshold=hr_thr,
        health_threshold=hl_thr,
        save_dir=reports_dir / "final_test_outputs",
    )

    # Distance-interval breakdown (0-2, 2-5, 5-8, 8-10 km) + Median Abs Error
    fault_mask = (y_test_cls != HEALTHY_CLASS_INDEX) & np.isfinite(y_test_dist)
    err_abs = np.abs(test_preds_cal.distance_km_raw[fault_mask] - y_test_dist[fault_mask])
    true_d_f = y_test_dist[fault_mask]
    pred_d_f = test_preds_cal.distance_km_raw[fault_mask]
    interval_breakdown: dict[str, dict[str, Any]] = {}
    for lo, hi in ((0.0, 2.0), (2.0, 5.0), (5.0, 8.0), (8.0, 10.0)):
        imask = (true_d_f >= lo) & (true_d_f <= hi if hi == 10.0 else true_d_f < hi)
        if np.any(imask):
            interval_breakdown[f"{int(lo)}-{int(hi)} km"] = {
                "count": int(np.sum(imask)),
                "mae_km": round(float(np.mean(err_abs[imask])), 4),
                "rmse_km": round(float(np.sqrt(np.mean(err_abs[imask] ** 2))), 4),
                "median_abs_error_km": round(float(np.median(err_abs[imask])), 4),
            }

    # Check contradiction rates between 6-class argmax and binary heads
    cls_pred = test_preds_cal.predicted_class_index
    hr_contradict_05 = int(np.sum((cls_pred == HIGH_R_CLASS_INDEX) != (test_preds_default.high_r_pred == 1)))
    hr_contradict_cal = int(np.sum((cls_pred == HIGH_R_CLASS_INDEX) != (test_preds_cal.high_r_pred == 1)))
    hl_contradict_05 = int(np.sum((cls_pred == HEALTHY_CLASS_INDEX) != (test_preds_default.cable_health_pred == 1)))
    hl_contradict_cal = int(np.sum((cls_pred == HEALTHY_CLASS_INDEX) != (test_preds_cal.cable_health_pred == 1)))

    # 3. Collect and evaluate all discovered deep-learning ablation checkpoints on the IDENTICAL test set
    comparison_rows: list[dict[str, Any]] = [
        {
            "Model": "Random Forest (Tab. Features)",
            "Accuracy": base_doc["rf_classifier_test"]["accuracy"],
            "Balanced Acc": base_doc["rf_classifier_test"]["balanced_accuracy"],
            "Macro Precision": base_doc["rf_classifier_test"]["macro_precision"],
            "Macro Recall": base_doc["rf_classifier_test"]["macro_recall"],
            "Macro F1": base_doc["rf_classifier_test"]["macro_f1"],
            "Location MAE (km)": base_doc["rf_regressor_test"]["mae_km"],
            "Location RMSE (km)": base_doc["rf_regressor_test"]["rmse_km"],
            "High-R F1": base_doc["rf_classifier_test"]["per_class_metrics"]["HIGH_R"]["f1_score"],
            "Health ROC-AUC": None,
        },
        {
            "Model": "RBF SVM (Tab. Features)",
            "Accuracy": base_doc["svm_classifier_test"]["accuracy"],
            "Balanced Acc": base_doc["svm_classifier_test"]["balanced_accuracy"],
            "Macro Precision": base_doc["svm_classifier_test"]["macro_precision"],
            "Macro Recall": base_doc["svm_classifier_test"]["macro_recall"],
            "Macro F1": base_doc["svm_classifier_test"]["macro_f1"],
            "Location MAE (km)": None,
            "Location RMSE (km)": None,
            "High-R F1": base_doc["svm_classifier_test"]["per_class_metrics"]["HIGH_R"]["f1_score"],
            "Health ROC-AUC": None,
        },
        {
            "Model": "Original CNN-BiLSTM-SE (Before Fix)",
            "Accuracy": base_doc["orig_cnn_bilstm_se_7200"]["classification"]["accuracy"],
            "Balanced Acc": base_doc["orig_cnn_bilstm_se_7200"]["classification"]["balanced_accuracy"],
            "Macro Precision": base_doc["orig_cnn_bilstm_se_7200"]["classification"]["macro_precision"],
            "Macro Recall": base_doc["orig_cnn_bilstm_se_7200"]["classification"]["macro_recall"],
            "Macro F1": base_doc["orig_cnn_bilstm_se_7200"]["classification"]["macro_f1"],
            "Location MAE (km)": base_doc["orig_cnn_bilstm_se_7200"]["localization_oracle_masked"]["mae_km"],
            "Location RMSE (km)": base_doc["orig_cnn_bilstm_se_7200"]["localization_oracle_masked"]["rmse_km"],
            "High-R F1": base_doc["orig_cnn_bilstm_se_7200"]["high_r_detection"]["f1_score"],
            "Health ROC-AUC": base_doc["orig_cnn_bilstm_se_7200"]["cable_health_classification"]["roc_auc"],
        },
    ]

    ablation_rows: list[dict[str, Any]] = []
    seen_exps: set[str] = set()
    for root_dir in ablation_roots:
        if not root_dir.exists():
            continue
        for ckpt in sorted(root_dir.glob("*/checkpoints/best_model.pt")):
            exp_name = ckpt.parent.parent.name
            if exp_name in seen_exps:
                continue
            seen_exps.add(exp_name)
            p = load_model_checkpoint(ckpt, device="cpu")
            # Calibrate binary thresholds strictly on val for fair comparison if auxiliary heads active
            _, v_p = evaluate_multitask_model(
                p.model, val_b, standardizer=p.standardizer, waveform_source="raw", batch_size=128, split_name="val", model_name=exp_name
            )
            c_thr = calibrate_binary_thresholds(v_p, val_b.y_class)
            t_rep, _ = evaluate_multitask_model(
                p.model,
                test_b,
                standardizer=p.standardizer,
                loss_fn=p.model.build_loss_fn(),
                waveform_source="raw",
                batch_size=128,
                split_name="test",
                model_name=exp_name,
                high_r_threshold=float(c_thr["high_r_threshold"]),
                health_threshold=float(c_thr["health_threshold"]),
            )
            row = {
                "Model": exp_name,
                "Accuracy": t_rep.classification.accuracy,
                "Balanced Acc": t_rep.classification.balanced_accuracy,
                "Macro Precision": t_rep.classification.macro_precision,
                "Macro Recall": t_rep.classification.macro_recall,
                "Macro F1": t_rep.classification.macro_f1,
                "Location MAE (km)": t_rep.localization_oracle_masked.mae_km,
                "Location RMSE (km)": t_rep.localization_oracle_masked.rmse_km,
                "High-R F1": t_rep.high_r_detection.f1_score,
                "Health ROC-AUC": t_rep.cable_health_classification.roc_auc,
            }
            ablation_rows.append(row)

    final_row = {
        "Model": "Optimized CNN-BiLSTM-SE (Multi-Task)",
        "Accuracy": test_cal.classification.accuracy,
        "Balanced Acc": test_cal.classification.balanced_accuracy,
        "Macro Precision": test_cal.classification.macro_precision,
        "Macro Recall": test_cal.classification.macro_recall,
        "Macro F1": test_cal.classification.macro_f1,
        "Location MAE (km)": test_cal.localization_oracle_masked.mae_km,
        "Location RMSE (km)": test_cal.localization_oracle_masked.rmse_km,
        "High-R F1": test_cal.high_r_detection.f1_score,
        "Health ROC-AUC": test_cal.cable_health_classification.roc_auc,
    }
    comparison_rows.extend(ablation_rows)
    comparison_rows.append(final_row)
    pd.DataFrame(comparison_rows).to_csv(reports_dir / "model_comparison_table.csv", index=False)
    pd.DataFrame(ablation_rows + [final_row]).to_csv(reports_dir / "ablation_study_table.csv", index=False)

    # 4. Generate ALL Phase 11 plots from final model outputs & training history!
    hist_csv = final_ckpt_path.parent.parent / "history" / "epoch_metrics.csv"
    if hist_csv.exists():
        shutil.copy2(hist_csv, reports_dir / "training_history.csv")
        df_h = pd.read_csv(hist_csv)
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
        ep = df_h["epoch"].to_numpy()
        axes[0].plot(ep, df_h["train_total_loss"], marker="o", linewidth=1.6, label="Train Total Loss")
        axes[0].plot(ep, df_h["val_total_loss"], marker="s", linewidth=1.6, label="Val Total Loss")
        axes[0].set(title="Training & Validation Loss", xlabel="Epoch", ylabel="Loss")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        axes[1].plot(ep, df_h["val_accuracy"], marker="o", linewidth=1.6, label="Val Accuracy")
        axes[1].plot(ep, df_h["val_macro_f1"], marker="s", linewidth=1.6, label="Val Macro F1")
        axes[1].set(title="Validation Accuracy & Macro F1", xlabel="Epoch", ylabel="Score", ylim=(0.0, 1.02))
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()

        axes[2].plot(ep, df_h["val_distance_mae_km"], marker="d", color="#009688", linewidth=1.6, label="Val Distance MAE")
        axes[2].set(title="Validation Distance Localization MAE (km)", xlabel="Epoch", ylabel="MAE (km)")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend()
        fig.tight_layout()
        fig.savefig(reports_dir / "training_curves.png", dpi=150)
        plt.close(fig)

    # Confusion Matrix 6x6
    cm6 = np.asarray(test_cal.classification.confusion_matrix, dtype=np.int64)
    labels6 = test_cal.classification.class_labels
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(cm6, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(labels6)),
        yticks=np.arange(len(labels6)),
        xticklabels=labels6,
        yticklabels=labels6,
        xlabel="Predicted Fault Class",
        ylabel="Actual Fault Class",
        title=f"Optimized CNN-BiLSTM-SE Test Confusion Matrix (n={len(y_test_cls)}, Acc={test_cal.classification.accuracy:.2%})",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    th6 = cm6.max() / 2.0 if cm6.size else 0.0
    for i in range(cm6.shape[0]):
        for j in range(cm6.shape[1]):
            ax.text(j, i, str(int(cm6[i, j])), ha="center", va="center", color="white" if cm6[i, j] > th6 else "black", fontsize=9)
    fig.tight_layout()
    fig.savefig(reports_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # High-R & Cable Health 2x2 confusion matrices
    _plot_2x2_cm(
        test_cal.high_r_detection.confusion_matrix_2x2,
        ("Non-High-R", "High-R"),
        f"High-R Confusion Matrix (thr={hr_thr:.2f}, F1={test_cal.high_r_detection.f1_score:.3f})",
        reports_dir / "high_r_confusion_matrix.png",
    )
    _plot_2x2_cm(
        test_cal.cable_health_classification.confusion_matrix_2x2,
        ("Faulted", "Healthy"),
        f"Cable Health Confusion Matrix (thr={hl_thr:.2f}, Acc={test_cal.cable_health_classification.accuracy:.2%})",
        reports_dir / "cable_health_confusion_matrix.png",
    )

    # ROC Curves & Precision-Recall Curves (High-R & Cable Health)
    y_hr_t = (y_test_cls == HIGH_R_CLASS_INDEX).astype(int)
    y_hl_t = (y_test_cls == HEALTHY_CLASS_INDEX).astype(int)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    fpr_hr, tpr_hr, _ = roc_curve(y_hr_t, test_preds_cal.high_r_prob)
    fpr_hl, tpr_hl, _ = roc_curve(y_hl_t, test_preds_cal.cable_healthy_prob)
    ax1.plot(fpr_hr, tpr_hr, label=f"High-R (AUC={auc(fpr_hr, tpr_hr):.4f})", linewidth=2)
    ax1.plot(fpr_hl, tpr_hl, label=f"Cable Health (AUC={auc(fpr_hl, tpr_hl):.4f})", linewidth=2)
    ax1.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax1.set(title="Binary Heads ROC Curves (Test)", xlabel="False Positive Rate", ylabel="True Positive Rate")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    p_hr, r_hr, _ = precision_recall_curve(y_hr_t, test_preds_cal.high_r_prob)
    p_hl, r_hl, _ = precision_recall_curve(y_hl_t, test_preds_cal.cable_healthy_prob)
    ax2.plot(r_hr, p_hr, label=f"High-R (F1@{hr_thr:.2f}={test_cal.high_r_detection.f1_score:.3f})", linewidth=2)
    ax2.plot(r_hl, p_hl, label=f"Cable Health (F1@{hl_thr:.2f}={test_cal.cable_health_classification.f1_score:.3f})", linewidth=2)
    ax2.set(title="Binary Heads Precision-Recall Curves (Test)", xlabel="Recall", ylabel="Precision")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(reports_dir / "roc_and_pr_curves.png", dpi=150)
    plt.close(fig)

    # Predicted vs Actual Distance + Location Error Distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8))
    ax1.scatter(true_d_f, pred_d_f, alpha=0.45, s=18, color="#00A8C6")
    ax1.plot([0, 10], [0, 10], "r--", linewidth=1.5, label="Ideal (y = x)")
    ax1.set(
        title=f"Predicted vs Actual Fault Location (MAE={test_cal.localization_oracle_masked.mae_km:.3f} km)",
        xlabel="Actual Distance (km)",
        ylabel="Predicted Distance (km)",
        xlim=(0, 10),
        ylim=(0, 10),
    )
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.hist(pred_d_f - true_d_f, bins=30, color="#14B8A6", edgecolor="black", alpha=0.78)
    ax2.axvline(0.0, color="red", linestyle="--", linewidth=1.2)
    ax2.set(
        title=f"Distance Error Distribution (Median |err|={np.median(err_abs):.3f} km)",
        xlabel="Signed Error (Predicted - Actual, km)",
        ylabel="Fault Sample Count",
    )
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(reports_dir / "location_error_analysis.png", dpi=150)
    plt.close(fig)

    # Save complete consolidated evaluation bundle
    bundle = {
        "final_model_name": final_ckpt_path.parent.parent.name,
        "split_sizes": {k: len(v.sample_ids) for k, v in splits.items()},
        "validation_calibrated_thresholds": cal,
        "final_test_at_default_0_50": test_default.model_dump(mode="json"),
        "final_test_at_calibrated": test_cal.model_dump(mode="json"),
        "distance_interval_breakdown": interval_breakdown,
        "head_contradictions_test": {
            "high_r_vs_class_default_0_50": hr_contradict_05,
            "high_r_vs_class_calibrated": hr_contradict_cal,
            "health_vs_class_default_0_50": hl_contradict_05,
            "health_vs_class_calibrated": hl_contradict_cal,
            "total_test_samples": len(y_test_cls),
        },
        "comparison_table": comparison_rows,
        "ablation_table": ablation_rows + [final_row],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (reports_dir / "final_evaluation_bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bundle


def promote_final_checkpoint(final_ckpt_path: Path, *, version_tag: str = "cnn_bilstm_se_7200_v2.0.0") -> None:
    """Copy winning checkpoint into canonical `models/cnn_bilstm_se/` and register in SQLite."""
    settings = get_settings()
    best_pt = final_ckpt_path
    final_pt = final_ckpt_path.parent / "final_model.pt"
    exp_dir = final_ckpt_path.parent.parent
    models_dir = settings.resolve_path("models/cnn_bilstm_se")
    models_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, models_dir / "best_model.pth")
    shutil.copy2(final_pt if final_pt.exists() else best_pt, models_dir / "final_model.pth")
    cfg_json = exp_dir / "configs" / "model_config.json"
    if cfg_json.exists():
        shutil.copy2(cfg_json, models_dir / "model_config.json")
    norm_json = exp_dir / "configs" / "normalization_stats.json"
    if norm_json.exists():
        shutil.copy2(norm_json, models_dir / "normalization_parameters.json")

    engine = create_sqlite_engine(settings.resolved_database_url())
    init_db(engine)
    sf = create_session_factory(engine)
    eval_doc = json.loads((settings.resolve_path("reports/final_evaluation_bundle.json")).read_text(encoding="utf-8"))
    te = eval_doc["final_test_at_calibrated"]
    try:
        with sf() as sess:
            for art in sess.query(ModelArtifact).all():
                art.is_production = False
            existing = sess.query(ModelArtifact).filter_by(name="cnn_bilstm_se_multitask", version=version_tag).first()
            metrics_payload = {
                "accuracy": te["classification"]["accuracy"],
                "macro_f1": te["classification"]["macro_f1"],
                "distance_mae_km": te["localization_oracle_masked"]["mae_km"],
                "distance_rmse_km": te["localization_oracle_masked"]["rmse_km"],
                "high_r_f1": te["high_r_detection"]["f1_score"],
                "high_r_roc_auc": te["high_r_detection"]["roc_auc"],
                "cable_health_f1": te["cable_health_classification"]["f1_score"],
                "cable_health_roc_auc": te["cable_health_classification"]["roc_auc"],
            }
            if existing is not None:
                existing.artifact_path = str(best_pt.resolve())
                existing.metrics_json = metrics_payload
                existing.is_production = True
            else:
                sess.add(
                    ModelArtifact(
                        name="cnn_bilstm_se_multitask",
                        version=version_tag,
                        architecture="multitask_1d_cnn_bilstm_se",
                        artifact_path=str(best_pt.resolve()),
                        metrics_json=metrics_payload,
                        is_production=True,
                    )
                )
            sess.commit()
    finally:
        engine.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run reproducible Phase 9 ablations, final training, and Phase 11 reports.")
    parser.add_argument("--stage", choices=["ablations_a", "ablations_b", "final", "evaluate_all"], required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--lr", type=float, default=2.8e-3)
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings.logging, project_root=settings.project_root)
    splits = load_approved_splits(settings.resolve_path("datasets/processed"))
    ab_root = settings.resolve_path("experiments/results/phase9_ablations")

    if args.stage == "ablations_a":
        _run_ablation_variant("ablation_1_cnn_only", use_cnn=True, use_bilstm=False, use_se_attention=False, use_auxiliary_heads=True, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr, out_root=ab_root, splits=splits)
        _run_ablation_variant("ablation_3_cnn_se", use_cnn=True, use_bilstm=False, use_se_attention=True, use_auxiliary_heads=True, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr, out_root=ab_root, splits=splits)
    elif args.stage == "ablations_b":
        _run_ablation_variant("ablation_2_cnn_bilstm", use_cnn=True, use_bilstm=True, use_se_attention=False, use_auxiliary_heads=True, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr, out_root=ab_root, splits=splits)
        _run_ablation_variant("ablation_4_cnn_bilstm_se_core", use_cnn=True, use_bilstm=True, use_se_attention=True, use_auxiliary_heads=False, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr, out_root=ab_root, splits=splits)
    elif args.stage == "final":
        trainer = MultiTaskTrainer(settings)
        mcfg = _base_upgraded_model_config(use_cnn=True, use_bilstm=True, use_se_attention=True, use_auxiliary_heads=True)
        lcfg = _base_loss_config(cls_w=3.0, loc_w=2.0, hr_w=0.75, hl_w=0.75, hr_pos_w=2.0, hl_pos_w=2.0, focal_gamma=0.0)
        final_epochs = max(16, args.epochs)
        tcfg = MultiTaskTrainingConfig(
            experiment_name="cnn_bilstm_se_7200_v2",
            waveform_source="raw",
            standardize_inputs=True,
            symmetric_channel_scaling=True,
            epochs=final_epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            weight_decay=1.0e-4,
            early_stopping_patience=12,
            monitor_metric="val_total_loss",
            lr_scheduler_type="cosine",
            enable_tensorboard=True,
            evaluate_test_after_training=False,
            model_config_override=mcfg,
            loss_config=lcfg,
            random_seed=42,
        )

        def _cb(rec: Any) -> None:
            print(
                f"[FINAL v2] Ep {rec.epoch:2d}/{final_epochs} | tr={rec.train_total_loss:.3f} val={rec.val_total_loss:.3f} "
                f"(ce={rec.val_fault_class_loss:.3f}, dst={rec.val_distance_loss:.3f}) "
                f"| acc={rec.val_accuracy:.4f} F1={rec.val_macro_f1:.4f} MAE={rec.val_distance_mae_km:.3f}km"
                f"{' *BEST*' if rec.is_best_epoch else ''}",
                flush=True,
            )

        rep = trainer.run(splits, config=tcfg, progress_callback=_cb)
        print(f"Final v2 finished -> best_ep={rep.best_epoch}, ckpt={rep.saved_paths['best_checkpoint_pt']}", flush=True)
    elif args.stage == "evaluate_all":
        final_ckpt = settings.resolve_path("experiments/results/cnn_bilstm_se_7200_v2/checkpoints/best_model.pt")
        bundle = generate_phase11_suite(
            final_ckpt_path=final_ckpt,
            baseline_summary_path=settings.resolve_path("experiments/results/baseline_75_15_10_2048/reports/old_dl_and_baselines_summary.json"),
            ablation_roots=[
                ab_root,
                settings.resolve_path("experiments/results/stage1_loss_study"),
            ],
            reports_dir=settings.resolve_path("reports"),
            splits=splits,
        )
        promote_final_checkpoint(final_ckpt)
        # Update top-level reports/evaluation_report.json as well with complete calibrated metrics
        shutil.copy2(settings.resolve_path("reports/final_test_outputs/test_evaluation.json"), settings.resolve_path("reports/evaluation_report.json"))
        print(json.dumps(bundle["comparison_table"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
