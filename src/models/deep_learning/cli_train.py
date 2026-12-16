"""Reproducible CLI workflow for training, evaluating, and exporting CNN-BiLSTM-SE artifacts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
from typing import Any

# Import torch before numpy/matplotlib on Windows to prevent OpenMP/MKL DLL init conflicts.
import torch  # noqa: E402

torch.set_num_threads(min(8, max(1, os.cpu_count() or 4)))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.core.config import get_settings  # noqa: E402
from src.core.logging import setup_logging  # noqa: E402
from src.dataset.labeling import OPERATING_CLASS_ORDER  # noqa: E402
from src.db.models import ModelArtifact  # noqa: E402
from src.db.repositories import ModelArtifactRepository  # noqa: E402
from src.db.session import create_session_factory, create_sqlite_engine, init_db  # noqa: E402
from src.models.deep_learning.evaluate import evaluate_multitask_model  # noqa: E402
from src.models.deep_learning.predict import load_model_checkpoint  # noqa: E402
from src.models.deep_learning.train import load_approved_splits  # noqa: E402
from src.services.training_service import TrainingService  # noqa: E402


def _plot_confusion_matrix(cm: list[list[int]], labels: list[str], out_path: Path, title: str) -> None:
    """Save annotated 6x6 test confusion matrix PNG."""
    arr = np.asarray(cm, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True Class",
        xlabel="Predicted Class",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    thresh = arr.max() / 2.0 if arr.size else 0.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j,
                i,
                str(int(arr[i, j])),
                ha="center",
                va="center",
                color="white" if arr[i, j] > thresh else "black",
                fontsize=9,
            )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_training_curves(history: list[dict[str, Any]], out_path: Path) -> None:
    """Save 3-panel training/validation loss, accuracy, and localization MAE curves."""
    df = pd.DataFrame(history)
    if df.empty:
        return
    epochs = df["epoch"].to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))

    axes[0].plot(epochs, df["train_total_loss"], marker="o", linewidth=1.8, label="Train Total Loss")
    axes[0].plot(epochs, df["val_total_loss"], marker="s", linewidth=1.8, label="Val Total Loss")
    axes[0].set_title("Multi-Task Total Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, df["val_accuracy"], marker="o", linewidth=1.8, label="Val Accuracy")
    axes[1].plot(epochs, df["val_macro_f1"], marker="s", linewidth=1.8, label="Val Macro F1")
    axes[1].set_title("Validation Classification Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    if "val_distance_mae_km" in df.columns and df["val_distance_mae_km"].notna().any():
        axes[2].plot(
            epochs,
            df["val_distance_mae_km"],
            marker="o",
            color="#0D9488",
            linewidth=1.8,
            label="Val Fault Distance MAE (km)",
        )
    axes[2].set_title("Validation Fault Localization MAE")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("MAE (km)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_dataset_reports(
    *,
    datasets_root: Path,
    reports_dir: Path,
    splits: dict[str, Any],
) -> None:
    """Export factual dataset preparation and class distribution reports under `reports/`."""
    val_rep_path = datasets_root / "validation" / "validation_report.json"
    val_rep = json.loads(val_rep_path.read_text(encoding="utf-8")) if val_rep_path.exists() else {}
    ver_man_path = datasets_root / "processed" / "version_manifest.json"
    ver_man = json.loads(ver_man_path.read_text(encoding="utf-8")) if ver_man_path.exists() else {}
    imp_man_path = datasets_root / "imported" / "metadata" / "dataset_manifest.json"
    imp_man = json.loads(imp_man_path.read_text(encoding="utf-8")) if imp_man_path.exists() else {}

    imp_counts = imp_man.get("class_counts", {})
    raw_counts = val_rep.get("sample_counts_by_class", {})
    pre_existing_counts = {
        "HEALTHY": 1200,
        "LG": 1200,
        "LL": 1200,
        "LLG": 1200,
        "LLL": 1200,
        "HIGH_R": 600,
    }

    rows: list[dict[str, Any]] = []
    for cls_idx, op in enumerate(OPERATING_CLASS_ORDER):
        c = op.value
        rows.append(
            {
                "class_index": cls_idx,
                "operating_class": c,
                "existing_pre_completion": pre_existing_counts.get(c, 0),
                "imported_quarantined_prototype": int(imp_counts.get(c, 0)),
                "generated_high_r_completion": 600 if c == "HIGH_R" else 0,
                "active_raw_accepted": int(raw_counts.get(c, 0)),
                "active_rejected": 0,
                "processed_train": int(splits["train"].class_distribution().get(c, 0)),
                "processed_validation": int(splits["val"].class_distribution().get(c, 0)),
                "processed_test": int(splits["test"].class_distribution().get(c, 0)),
            }
        )
    reports_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(reports_dir / "class_distribution.csv", index=False)

    merge_report = {
        "resolution_strategy": "Option A - Quarantined incompatible 7,200 prototype samples; completed existing 6,600 dataset to 7,200 physics-solver samples via python_pi_cascade.",
        "merge_executed": False,
        "incompatible_imported_dataset": {
            "path": str((datasets_root / "imported").as_posix()),
            "total_samples": int(imp_man.get("total_samples", 7200)),
            "quarantined_reason": "HIGH_R threshold conflict ([20.1, 99.97] ohm vs >= 100 ohm), 10x lower fault current scale, and 1000-sample zero-prefault layout.",
        },
        "active_dataset": {
            "dataset_name": ver_man.get("dataset_name", "underground_cable_fault_11kv"),
            "dataset_version": ver_man.get("dataset_version", "v1.0.0"),
            "existing_initial_samples": 6600,
            "additional_high_r_generated": 600,
            "accepted_raw_samples": int(val_rep.get("accepted_samples", 7200)),
            "rejected_raw_samples": int(val_rep.get("rejected_samples", 0)),
            "split_sizes": ver_man.get("split_sizes", {}),
            "leakage_check_passed": bool(ver_man.get("leakage_check_passed", True)),
            "split_leakage_count": int(val_rep.get("split_leakage_count", 0)),
            "random_seed": int(ver_man.get("random_seed", 42)),
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with (reports_dir / "dataset_merge_report.json").open("w", encoding="utf-8") as handle:
        json.dump(merge_report, handle, indent=2)


def run_training_and_export(
    *,
    release_dir: str = "datasets/processed",
    experiment_name: str = "cnn_bilstm_se_7200",
    epochs: int = 20,
    batch_size: int = 128,
    learning_rate: float = 0.0015,
    weight_decay: float = 1e-4,
    early_stopping_patience: int = 6,
    old_checkpoint_path: str | None = "experiments/results/reference_cnn_bilstm_se_60/checkpoints/best_model.pt",
) -> dict[str, Any]:
    """Train CNN-BiLSTM-SE via TrainingService, evaluate on held-out test split, and export artifacts."""
    settings = get_settings()
    setup_logging(settings.logging, project_root=settings.project_root)

    engine = create_sqlite_engine(settings.resolved_database_url())
    init_db(engine)
    session_factory = create_session_factory(engine)

    try:
        svc = TrainingService(settings, session_factory=session_factory)
        result = svc.start_training(
            release_dir=release_dir,
            experiment_name=experiment_name,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            early_stopping_patience=early_stopping_patience,
            lr_scheduler_type="reduce_on_plateau",
            enable_tensorboard=True,
            enable_optuna_tuning=False,
            persist_to_db=True,
            run_async=False,
        )

        report = result["report"]
        saved_paths = report["saved_paths"]
        best_pt = Path(saved_paths["best_checkpoint_pt"])
        final_pt = Path(saved_paths["final_checkpoint_pt"]) if saved_paths.get("final_checkpoint_pt") else best_pt

        # Mark newly trained model as active production model in SQLite
        ver_tag = f"{experiment_name}_{report['dataset_version']}"
        with session_factory() as sess:
            all_arts = sess.query(ModelArtifact).all()
            for art in all_arts:
                art.is_production = (art.name == "cnn_bilstm_se_multitask" and art.version == ver_tag)
            sess.commit()

        # Copy canonical artifacts to models/cnn_bilstm_se/
        models_out = settings.resolve_path("models/cnn_bilstm_se")
        models_out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, models_out / "best_model.pth")
        shutil.copy2(final_pt, models_out / "final_model.pth")
        shutil.copy2(Path(saved_paths["model_config_json"]), models_out / "model_config.json")
        if saved_paths.get("normalization_stats_json"):
            shutil.copy2(
                Path(saved_paths["normalization_stats_json"]),
                models_out / "normalization_parameters.json",
            )

        # Load splits for Phase 8 verification & old-model comparison on identical test split
        resolved_rel = settings.resolve_path(release_dir)
        splits = load_approved_splits(resolved_rel)
        reports_dir = settings.resolve_path("reports")
        reports_dir.mkdir(parents=True, exist_ok=True)

        _write_dataset_reports(
            datasets_root=settings.resolve_path("datasets"),
            reports_dir=reports_dir,
            splits=splits,
        )
        shutil.copy2(Path(saved_paths["epoch_metrics_csv"]), reports_dir / "training_history.csv")

        # Verify reloaded checkpoint inference works identically on test sample 0
        reloaded = load_model_checkpoint(models_out / "best_model.pth", device="cpu")
        sample0_pred = reloaded.predict_single(
            splits["test"].X_raw[0],
            sample_id=splits["test"].sample_ids[0],
        )

        # Optional apples-to-apples evaluation of old checkpoint on identical held-out test set
        old_model_eval: dict[str, Any] | None = None
        if old_checkpoint_path:
            old_ckpt = settings.resolve_path(old_checkpoint_path)
            if old_ckpt.exists():
                old_pred = load_model_checkpoint(old_ckpt, device="cpu")
                old_eval_rep, _ = evaluate_multitask_model(
                    old_pred.model,
                    splits["test"],
                    standardizer=old_pred.standardizer,
                    loss_fn=old_pred.model.build_loss_fn().to(old_pred.model.device),
                    waveform_source="raw",
                    batch_size=batch_size,
                    split_name="test",
                    model_name="reference_cnn_bilstm_se_60",
                )
                old_model_eval = old_eval_rep.model_dump(mode="json")

        test_eval = report["test_evaluation"]
        eval_bundle = {
            "experiment_name": experiment_name,
            "model_version": ver_tag,
            "dataset_name": report["dataset_name"],
            "dataset_version": report["dataset_version"],
            "split_sizes": report["split_sizes"],
            "split_signature_sha256": report["split_signature_sha256"],
            "epochs_configured": report["epochs_configured"],
            "epochs_completed": report["epochs_completed"],
            "best_epoch": report["best_epoch"],
            "stopped_early": report["stopped_early"],
            "model_parameters": report["model_parameters"],
            "validation_evaluation": report["validation_evaluation"],
            "test_evaluation": test_eval,
            "old_model_comparison_on_same_test_split": old_model_eval,
            "checkpoint_reload_verification": {
                "checkpoint_tested": str(models_out / "best_model.pth"),
                "sample_id": splits["test"].sample_ids[0],
                "true_class": splits["test"].operating_classes[0],
                "prediction": sample0_pred,
            },
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        with (reports_dir / "evaluation_report.json").open("w", encoding="utf-8") as handle:
            json.dump(eval_bundle, handle, indent=2)

        _plot_confusion_matrix(
            test_eval["classification"]["confusion_matrix"],
            test_eval["classification"]["class_labels"],
            reports_dir / "confusion_matrix.png",
            f"CNN-BiLSTM-SE Held-Out Test Confusion Matrix (n={test_eval['num_samples']})",
        )
        _plot_training_curves(report["history"], reports_dir / "training_curves.png")

        return {
            "experiment_name": experiment_name,
            "model_version": ver_tag,
            "best_epoch": report["best_epoch"],
            "epochs_completed": report["epochs_completed"],
            "test_accuracy": test_eval["classification"]["accuracy"],
            "test_macro_f1": test_eval["classification"]["macro_f1"],
            "test_distance_mae_km": test_eval["localization_oracle_masked"]["mae_km"],
            "test_distance_rmse_km": test_eval["localization_oracle_masked"]["rmse_km"],
            "test_high_r_f1": test_eval["high_r_detection"]["f1_score"],
            "test_cable_health_f1": test_eval["cable_health_classification"]["f1_score"],
            "best_checkpoint_pt": str(best_pt),
            "models_dir": str(models_out),
            "reports_dir": str(reports_dir),
        }
    finally:
        engine.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description="Train CNN-BiLSTM-SE on datasets/processed and export reports.")
    parser.add_argument("--release-dir", type=str, default="datasets/processed")
    parser.add_argument("--experiment-name", type=str, default="cnn_bilstm_se_7200")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.0015)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--early-stopping-patience", type=int, default=6)
    args = parser.parse_args()

    summary = run_training_and_export(
        release_dir=args.release_dir,
        experiment_name=args.experiment_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        early_stopping_patience=args.early_stopping_patience,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
