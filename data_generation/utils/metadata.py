"""Metadata aggregation, class distribution reporting, and dataset diagnostic plots."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_generation.config import OfflineGenerationConfig
from data_generation.simulation_engine.base_engine import CHANNEL_NAMES
from data_generation.utils.reproducibility import config_digest
from src.dataset.labeling import OPERATING_CLASS_ORDER

CLASS_ORDER = [op.value for op in OPERATING_CLASS_ORDER]


def load_raw_class_metadata(raw_root: Path) -> pd.DataFrame:
    """Load and concatenate metadata CSVs from `datasets/raw/<CLASS>/class_metadata.csv`."""
    frames: list[pd.DataFrame] = []
    for cls_name in CLASS_ORDER:
        csv_path = raw_root / cls_name / "class_metadata.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            if not df.empty:
                frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def write_dataset_metadata_bundle(
    cfg: OfflineGenerationConfig,
    *,
    datasets_root: Path,
    split_sizes: dict[str, int],
    split_manifest_df: pd.DataFrame | None = None,
    validation_summary: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Write combined metadata CSV, class_distribution.csv, and dataset_manifest.json."""
    raw_root = datasets_root / "raw"
    meta_dir = datasets_root / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    combined_df = load_raw_class_metadata(raw_root)
    if split_manifest_df is not None and not combined_df.empty and "split" in split_manifest_df.columns:
        split_lookup = dict(zip(split_manifest_df["sample_id"].astype(str), split_manifest_df["split"].astype(str), strict=False))
        combined_df["split"] = combined_df["sample_id"].astype(str).map(split_lookup).fillna("unassigned")

    meta_csv_path = meta_dir / "dataset_metadata.csv"
    combined_df.to_csv(meta_csv_path, index=False)

    total_n = max(1, len(combined_df))
    dist_rows: list[dict[str, Any]] = []
    for idx, cls_name in enumerate(CLASS_ORDER):
        cnt = int((combined_df["operating_class"] == cls_name).sum()) if not combined_df.empty else 0
        dist_rows.append(
            {
                "class_index": idx,
                "operating_class": cls_name,
                "count": cnt,
                "percentage": round((cnt / total_n) * 100.0, 2) if len(combined_df) else 0.0,
            }
        )
    dist_csv_path = meta_dir / "class_distribution.csv"
    pd.DataFrame(dist_rows).to_csv(dist_csv_path, index=False)

    split_by_class: dict[str, dict[str, int]] = {}
    if not combined_df.empty and "split" in combined_df.columns:
        for sp_name, sp_df in combined_df.groupby("split"):
            split_by_class[str(sp_name)] = {
                cls_name: int((sp_df["operating_class"] == cls_name).sum()) for cls_name in CLASS_ORDER
            }

    manifest_payload = {
        "dataset_name": cfg.dataset.dataset_name,
        "dataset_version": cfg.dataset.dataset_version,
        "config_sha256": config_digest(cfg),
        "random_seed": cfg.dataset.random_seed,
        "high_r_threshold_ohm": cfg.sampling_bounds.high_r_threshold_ohm,
        "sampling_rate_hz": cfg.simulation.sampling_rate_hz,
        "signal_duration_sec": cfg.simulation.duration_sec,
        "processed_window_samples": cfg.preprocessing.window_size_samples,
        "channels": list(CHANNEL_NAMES),
        "total_accepted_samples": int(len(combined_df)),
        "class_distribution": {r["operating_class"]: r["count"] for r in dist_rows},
        "split_sizes": split_sizes,
        "class_distribution_by_split": split_by_class,
        "validation_summary": validation_summary or {},
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": cfg.model_dump(mode="json"),
    }
    manifest_json_path = meta_dir / "dataset_manifest.json"
    with manifest_json_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest_payload, handle, indent=2)

    return {
        "dataset_metadata_csv": str(meta_csv_path),
        "class_distribution_csv": str(dist_csv_path),
        "dataset_manifest_json": str(manifest_json_path),
    }


def generate_dataset_plots(
    *,
    datasets_root: Path,
    validation_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate waveform examples, class distribution, and signal quality charts in `datasets/plots/`."""
    raw_root = datasets_root / "raw"
    plots_root = datasets_root / "plots"
    ex_dir = plots_root / "waveform_examples"
    cd_dir = plots_root / "class_distribution"
    sq_dir = plots_root / "signal_quality"
    for d in (ex_dir, cd_dir, sq_dir):
        d.mkdir(parents=True, exist_ok=True)

    meta_df = load_raw_class_metadata(raw_root)
    saved_examples: list[str] = []

    for cls_name in CLASS_ORDER:
        cls_dir = raw_root / cls_name
        shards = sorted(cls_dir.glob("batch_*.npz"))
        if not shards:
            continue
        with np.load(shards[0], allow_pickle=False) as arc:
            x_arr = np.asarray(arc["X"], dtype=np.float32)
            t_arr = np.asarray(arc["time_s"], dtype=np.float32)
            if len(x_arr) == 0:
                continue
            wf = x_arr[0]

        fig, (ax_v, ax_i) = plt.subplots(2, 1, figsize=(9.5, 5.4), sharex=True)
        for ch_idx, lbl in enumerate(("Va", "Vb", "Vc")):
            ax_v.plot(t_arr, wf[:, ch_idx], linewidth=1.1, label=lbl)
        ax_v.set_ylabel("Voltage (V)")
        ax_v.set_title(f"Representative Waveform — {cls_name}")
        ax_v.legend(loc="upper right", ncol=3, fontsize=8)
        ax_v.grid(True, alpha=0.3)

        for ch_idx, lbl in enumerate(("Ia", "Ib", "Ic"), start=3):
            ax_i.plot(t_arr, wf[:, ch_idx], linewidth=1.1, label=lbl)
        ax_i.set_xlabel("Time (s)")
        ax_i.set_ylabel("Current (A)")
        ax_i.legend(loc="upper right", ncol=3, fontsize=8)
        ax_i.grid(True, alpha=0.3)
        fig.tight_layout()
        out_png = ex_dir / f"{cls_name}_example.png"
        fig.savefig(out_png, dpi=140)
        plt.close(fig)
        saved_examples.append(str(out_png))

    dist_png = cd_dir / "class_distribution.png"
    if not meta_df.empty:
        counts = [int((meta_df["operating_class"] == c).sum()) for c in CLASS_ORDER]
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        bars = ax.bar(CLASS_ORDER, counts, color=["#22C55E", "#00C2D6", "#14B8A6", "#3B82F6", "#A855F7", "#F59E0B"])
        ax.set_title("Generated Synthetic Dataset Class Distribution")
        ax.set_ylabel("Sample Count")
        ax.grid(axis="y", alpha=0.3)
        for b, cnt in zip(bars, counts, strict=True):
            ax.text(b.get_x() + b.get_width() / 2.0, b.get_height(), str(cnt), ha="center", va="bottom", fontsize=9)
        fig.tight_layout()
        fig.savefig(dist_png, dpi=140)
        plt.close(fig)

    sq_png = sq_dir / "signal_quality_summary.png"
    if not meta_df.empty and {"va_rms_v", "ia_rms_a"}.issubset(meta_df.columns):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
        grouped = meta_df.groupby("operating_class", sort=False)
        classes_present = [c for c in CLASS_ORDER if c in grouped.groups]
        v_means = [float(grouped.get_group(c)["va_rms_v"].mean()) for c in classes_present]
        i_means = [float(grouped.get_group(c)["ia_rms_a"].mean()) for c in classes_present]
        ax1.bar(classes_present, v_means, color="#00C2D6")
        ax1.set_title("Mean Phase-A RMS Voltage by Class")
        ax1.set_ylabel("Va RMS (V)")
        ax1.grid(axis="y", alpha=0.3)
        ax2.bar(classes_present, i_means, color="#14B8A6")
        ax2.set_title("Mean Phase-A RMS Current by Class")
        ax2.set_ylabel("Ia RMS (A)")
        ax2.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(sq_png, dpi=140)
        plt.close(fig)
    elif validation_report:
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        ax.bar(
            ["Accepted", "Rejected"],
            [int(validation_report.get("accepted_samples", 0)), int(validation_report.get("rejected_samples", 0))],
            color=["#22C55E", "#EF4444"],
        )
        ax.set_title("Validation Acceptance Summary")
        fig.tight_layout()
        fig.savefig(sq_png, dpi=140)
        plt.close(fig)

    return {
        "waveform_examples": saved_examples,
        "class_distribution": str(dist_png) if dist_png.exists() else None,
        "signal_quality": str(sq_png) if sq_png.exists() else None,
    }
