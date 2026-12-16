"""Visualization generators for Phase 10 model comparison and scientific reporting."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.dataset.labeling import OPERATING_CLASS_ORDER
from src.evaluation.ablation import AblationEffectRecord
from src.evaluation.distance_analysis import DistanceRangeErrorRow

CLASS_LABELS = [op.value for op in OPERATING_CLASS_ORDER]


def plot_confusion_matrices_grid(
    confusion_matrices: dict[str, list[list[int]]],
    output_path: str | Path,
) -> Path:
    """Render side-by-side 6x6 test confusion matrix heatmaps across all compared models."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_models = len(confusion_matrices)
    ncols = min(3, max(1, n_models))
    nrows = math.ceil(n_models / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.4 * nrows), squeeze=False)
    flat_axes = axes.flatten()

    for idx, (model_name, cm_raw) in enumerate(confusion_matrices.items()):
        ax = flat_axes[idx]
        cm_arr = np.asarray(cm_raw, dtype=np.int64)
        sns.heatmap(
            cm_arr,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=CLASS_LABELS,
            yticklabels=CLASS_LABELS,
            ax=ax,
        )
        ax.set_title(model_name, fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted Class", fontsize=8)
        ax.set_ylabel("True Class", fontsize=8)
        ax.tick_params(axis="both", labelsize=7)

    for j in range(n_models, len(flat_axes)):
        flat_axes[j].axis("off")

    fig.suptitle("Six-Class Test Confusion Matrices Across Models", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_prediction_vs_actual_distance(
    *,
    y_true_distance_km: np.ndarray,
    y_class_true: np.ndarray,
    predictions_by_model: dict[str, np.ndarray],
    metrics_by_model: dict[str, dict[str, Any]],
    cable_length_km: float,
    output_path: str | Path,
) -> Path:
    """Render prediction-vs-actual fault distance scatter plots excluding Healthy rows."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    valid_fault = (np.asarray(y_class_true) != 0) & (~np.isnan(y_true_distance_km))
    yt = np.asarray(y_true_distance_km, dtype=np.float64)[valid_fault]

    n_models = len(predictions_by_model)
    ncols = min(3, max(1, n_models))
    nrows = math.ceil(n_models / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 4.4 * nrows), squeeze=False)
    flat_axes = axes.flatten()

    for idx, (model_name, yp_full) in enumerate(predictions_by_model.items()):
        ax = flat_axes[idx]
        yp = np.asarray(yp_full, dtype=np.float64)[valid_fault]
        mask_fin = ~np.isnan(yp)
        ax.scatter(yt[mask_fin], yp[mask_fin], alpha=0.85, s=42, edgecolors="k", linewidths=0.5)
        ax.plot([0.0, cable_length_km], [0.0, cable_length_km], "r--", linewidth=1.2, label="Ideal (y=x)")

        m_stats = metrics_by_model.get(model_name, {})
        mae_v = m_stats.get("mae_km")
        r2_v = m_stats.get("r2_score")
        mae_str = f"{mae_v:.3f} km" if mae_v is not None else "N/A"
        r2_str = f"{r2_v:.3f}" if r2_v is not None else "N/A"
        ax.set_title(f"{model_name}\nMAE={mae_str}, R2={r2_str}", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Actual Fault Distance (km)", fontsize=8)
        ax.set_ylabel("Predicted Distance (km)", fontsize=8)
        ax.set_xlim(-0.3, cable_length_km + 0.3)
        ax.set_ylim(-0.3, cable_length_km + 0.3)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=7.5, loc="upper left")

    for j in range(n_models, len(flat_axes)):
        flat_axes[j].axis("off")

    fig.suptitle(
        "Predicted vs. Actual Fault Distance on Faulted Test Samples",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_distance_range_errors(
    range_rows: list[DistanceRangeErrorRow],
    output_path: str | Path,
) -> Path:
    """Plot fault localization MAE (km) across distance intervals for every model."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    models: list[str] = list(dict.fromkeys(r.model_name for r in range_rows))
    bins: list[str] = list(dict.fromkeys(r.range_label for r in range_rows))
    lookup = {(r.model_name, r.range_label): r.mae_km for r in range_rows}

    fig, ax = plt.subplots(figsize=(max(8.5, 1.8 * len(bins)), 4.8))
    x = np.arange(len(bins), dtype=np.float64)
    width = 0.8 / max(1, len(models))

    for m_idx, model_name in enumerate(models):
        vals = [lookup.get((model_name, b)) or 0.0 for b in bins]
        offset = (m_idx - (len(models) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width * 0.92, label=model_name)

    ax.axhline(1.6, color="crimson", linestyle="--", linewidth=1.2, label="Paper Ref (~1.6 km MAE)")
    ax.set_xticks(x)
    ax.set_xticklabels(bins, rotation=15, ha="right", fontsize=8.5)
    ax.set_ylabel("Mean Absolute Error (km)", fontsize=9.5)
    ax.set_title("Localization Error Across Fault Distance Ranges", fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_model_comparison_overview(
    summary_rows: list[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Create 2x2 bar comparison of Accuracy/F1, MAE/RMSE, High-R & Health F1, and Latency."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    names = [str(r["model_name"]) for r in summary_rows]
    x = np.arange(len(names), dtype=np.float64)
    w = 0.35

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    # Panel 1: Classification Accuracy & Macro F1
    acc = [float(r["accuracy"]) for r in summary_rows]
    mf1 = [float(r["macro_f1"]) for r in summary_rows]
    axes[0, 0].bar(x - w / 2, acc, w, label="Accuracy")
    axes[0, 0].bar(x + w / 2, mf1, w, label="Macro F1")
    axes[0, 0].set_ylim(0.0, 1.05)
    axes[0, 0].set_title("6-Class Fault Classification", fontweight="bold")
    axes[0, 0].set_ylabel("Score")
    axes[0, 0].legend(fontsize=8)

    # Panel 2: Localization MAE & RMSE
    mae = [float(r["mae_km"]) if r.get("mae_km") is not None else 0.0 for r in summary_rows]
    rmse = [float(r["rmse_km"]) if r.get("rmse_km") is not None else 0.0 for r in summary_rows]
    axes[0, 1].bar(x - w / 2, mae, w, label="MAE (km)")
    axes[0, 1].bar(x + w / 2, rmse, w, label="RMSE (km)")
    axes[0, 1].axhline(1.6, color="crimson", linestyle="--", linewidth=1.1, label="Ref 1.6 km")
    axes[0, 1].set_title("Fault Distance Localization Error (Lower is Better)", fontweight="bold")
    axes[0, 1].set_ylabel("Error (km)")
    axes[0, 1].legend(fontsize=8)

    # Panel 3: High-R F1 & Cable Health F1
    hr_f1 = [float(r["high_r_f1"]) for r in summary_rows]
    hl_f1 = [float(r["cable_health_f1"]) for r in summary_rows]
    axes[1, 0].bar(x - w / 2, hr_f1, w, label="High-R F1")
    axes[1, 0].bar(x + w / 2, hl_f1, w, label="Cable Health F1")
    axes[1, 0].set_ylim(0.0, 1.05)
    axes[1, 0].set_title("High-R & Cable Health F1-Score", fontweight="bold")
    axes[1, 0].set_ylabel("F1-Score")
    axes[1, 0].legend(fontsize=8)

    # Panel 4: Inference Latency (ms/sample)
    lat = [float(r["single_sample_latency_ms"]) for r in summary_rows]
    axes[1, 1].bar(x, lat, width=0.5, color="teal", label="Single-Sample Latency (ms)")
    axes[1, 1].set_title("Single-Sample Inference Time", fontweight="bold")
    axes[1, 1].set_ylabel("Milliseconds (ms)")
    axes[1, 1].legend(fontsize=8)

    for ax in axes.flatten():
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=28, ha="right", fontsize=7.5)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.suptitle("Phase 10 Multi-Model Comparison Overview", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_ablation_contributions(
    ablation_records: list[AblationEffectRecord],
    output_path: str | Path,
) -> Path:
    """Visualize measured Macro-F1 and Localization MAE contributions from paired ablations."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    labels = [r.component_tested for r in ablation_records]
    d_f1 = [r.delta_macro_f1 for r in ablation_records]
    d_mae = [r.delta_localization_mae_km or 0.0 for r in ablation_records]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    x = np.arange(len(labels), dtype=np.float64)

    c_f1 = ["seagreen" if v >= 0 else "indianred" for v in d_f1]
    axes[0].bar(x, d_f1, color=c_f1)
    axes[0].axhline(0.0, color="black", linewidth=0.9)
    axes[0].set_title("Macro-F1 Contribution (Delta, Higher=Better)", fontweight="bold")
    axes[0].set_ylabel("Delta Macro-F1")

    c_mae = ["seagreen" if v <= 0 else "indianred" for v in d_mae]
    axes[1].bar(x, d_mae, color=c_mae)
    axes[1].axhline(0.0, color="black", linewidth=0.9)
    axes[1].set_title("Localization MAE Contribution (Delta km, Negative=Better)", fontweight="bold")
    axes[1].set_ylabel("Delta MAE (km)")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.suptitle("Ablation Study: Architectural Component Contributions", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
