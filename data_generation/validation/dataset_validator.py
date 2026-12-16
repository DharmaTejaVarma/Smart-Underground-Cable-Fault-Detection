"""Dataset-level validation across generated classes, metadata, and processed splits."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_generation.config import OfflineGenerationConfig
from data_generation.simulation_engine.base_engine import OperatingClass
from data_generation.utils.metadata import CLASS_ORDER, load_raw_class_metadata


def validate_completed_dataset(
    cfg: OfflineGenerationConfig,
    *,
    datasets_root: Path,
) -> dict[str, Any]:
    """Validate raw class archives, metadata integrity, HIGH_R/HEALTHY rules, and split leakage."""
    raw_root = datasets_root / "raw"
    proc_root = datasets_root / "processed"
    val_dir = datasets_root / "validation"
    val_dir.mkdir(parents=True, exist_ok=True)

    meta_df = load_raw_class_metadata(raw_root)
    rejected_frames: list[pd.DataFrame] = []
    class_audit: dict[str, dict[str, Any]] = {}
    generation_failures = 0
    shard_sample_total = 0

    for cls_name in CLASS_ORDER:
        cls_dir = raw_root / cls_name
        rej_csv = cls_dir / "rejected_samples.csv"
        if rej_csv.exists():
            rdf = pd.read_csv(rej_csv)
            if not rdf.empty:
                rejected_frames.append(rdf)
                generation_failures += len(rdf)

        shards = sorted(cls_dir.glob("batch_*.npz"))
        cls_shard_count = 0
        non_finite = 0
        shape_errors = 0
        for sp in shards:
            with np.load(sp, allow_pickle=False) as arc:
                x = np.asarray(arc["X"])
                cls_shard_count += int(x.shape[0])
                if x.ndim != 3 or x.shape[1] != cfg.validation.expected_sequence_length or x.shape[2] != 6:
                    shape_errors += int(x.shape[0])
                if not np.all(np.isfinite(x)):
                    non_finite += int(x.shape[0])
        shard_sample_total += cls_shard_count
        cls_meta = meta_df[meta_df["operating_class"] == cls_name] if not meta_df.empty else pd.DataFrame()
        class_audit[cls_name] = {
            "accepted_samples": int(len(cls_meta)),
            "shard_waveform_rows": cls_shard_count,
            "shape_errors": shape_errors,
            "non_finite_rows": non_finite,
            "shard_count": len(shards),
        }

    rejected_all = (
        pd.concat(rejected_frames, ignore_index=True)
        if rejected_frames
        else pd.DataFrame(columns=["sample_id", "scenario_id", "operating_class", "reasons"])
    )
    rejected_csv_path = val_dir / "rejected_samples.csv"
    rejected_all.to_csv(rejected_csv_path, index=False)

    # Metadata & physical invariant verification
    metadata_issues: list[str] = []
    if meta_df.empty:
        metadata_issues.append("No accepted dataset metadata rows found under datasets/raw/.")
    else:
        if meta_df["sample_id"].nunique() != len(meta_df):
            metadata_issues.append("Duplicate sample_id values detected in raw dataset metadata.")
        if meta_df["scenario_id"].nunique() != len(meta_df):
            metadata_issues.append("Duplicate scenario_id values detected in raw dataset metadata.")
        if shard_sample_total != len(meta_df):
            metadata_issues.append(
                f"Shard waveform count ({shard_sample_total}) != metadata row count ({len(meta_df)})."
            )

        healthy_df = meta_df[meta_df["operating_class"] == OperatingClass.HEALTHY.value]
        if not healthy_df.empty:
            if healthy_df["fault_location_km"].notna().any():
                metadata_issues.append("HEALTHY rows contain non-null fault_location_km.")
            if healthy_df["fault_resistance_ohm"].notna().any():
                metadata_issues.append("HEALTHY rows contain non-null fault_resistance_ohm.")

        high_r_df = meta_df[meta_df["operating_class"] == OperatingClass.HIGH_R.value]
        if not high_r_df.empty:
            min_hr = float(high_r_df["fault_resistance_ohm"].min())
            if high_r_df["fault_resistance_ohm"].isna().any() or min_hr < cfg.sampling_bounds.high_r_threshold_ohm:
                metadata_issues.append(
                    f"HIGH_R rows violate threshold >= {cfg.sampling_bounds.high_r_threshold_ohm} ohm (min={min_hr})."
                )

    # Split leakage verification if processed splits exist
    split_ids: dict[str, set[str]] = {}
    split_counts: dict[str, int] = {}
    for split_folder_name in ("train", "validation", "test"):
        sp_meta = proc_root / split_folder_name / "metadata.csv"
        if sp_meta.exists():
            sdf = pd.read_csv(sp_meta)
            split_ids[split_folder_name] = set(sdf["sample_id"].astype(str).tolist())
            split_counts[split_folder_name] = len(sdf)

    leakage_pairs = 0
    split_names = list(split_ids.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            leakage_pairs += len(split_ids[split_names[i]].intersection(split_ids[split_names[j]]))
    if leakage_pairs > 0:
        metadata_issues.append(f"Split leakage detected across processed splits ({leakage_pairs} overlapping IDs).")

    # Signal quality statistics across accepted samples
    signal_quality: dict[str, Any] = {}
    if not meta_df.empty and {"va_rms_v", "ia_rms_a", "max_voltage_abs_v", "max_current_abs_a"}.issubset(meta_df.columns):
        signal_quality = {
            "overall": {
                "va_rms_mean_v": round(float(meta_df["va_rms_v"].mean()), 3),
                "ia_rms_mean_a": round(float(meta_df["ia_rms_a"].mean()), 3),
                "max_voltage_abs_v": round(float(meta_df["max_voltage_abs_v"].max()), 3),
                "max_current_abs_a": round(float(meta_df["max_current_abs_a"].max()), 3),
            },
            "by_class": {
                cls_name: {
                    "count": int(len(sub)),
                    "va_rms_mean_v": round(float(sub["va_rms_v"].mean()), 3),
                    "ia_rms_mean_a": round(float(sub["ia_rms_a"].mean()), 3),
                    "ia_max_abs_a": round(float(sub["max_current_abs_a"].max()), 3),
                }
                for cls_name, sub in meta_df.groupby("operating_class", sort=False)
            },
        }

    accepted_count = int(len(meta_df))
    rejected_count = int(len(rejected_all))
    checks_passed = (
        accepted_count > 0
        and len(metadata_issues) == 0
        and all(v["shape_errors"] == 0 and v["non_finite_rows"] == 0 for v in class_audit.values())
    )

    report = {
        "dataset_name": cfg.dataset.dataset_name,
        "dataset_version": cfg.dataset.dataset_version,
        "validation_passed": checks_passed,
        "total_generated_samples": accepted_count + rejected_count,
        "accepted_samples": accepted_count,
        "rejected_samples": rejected_count,
        "generation_failures": generation_failures,
        "sample_counts_by_class": {c: class_audit[c]["accepted_samples"] for c in CLASS_ORDER},
        "class_audit": class_audit,
        "processed_split_sizes": split_counts,
        "split_leakage_count": leakage_pairs,
        "metadata_issues": metadata_issues,
        "signal_quality_statistics": signal_quality,
        "high_r_definition": f"fault_resistance_ohm >= {cfg.sampling_bounds.high_r_threshold_ohm} ohm",
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    report_path = val_dir / "validation_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return report
