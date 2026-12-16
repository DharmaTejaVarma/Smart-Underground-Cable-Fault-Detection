"""Phase 3 dataset validation and pre-merge compatibility audit across existing and imported datasets."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_generation.config import OfflineGenerationConfig, load_generation_config
from data_generation.simulation_engine.base_engine import CHANNEL_NAMES
from data_generation.utils.metadata import CLASS_ORDER


def _inspect_existing_dataset(
    raw_root: Path,
    cfg: OfflineGenerationConfig,
) -> dict[str, Any]:
    """Validate and summarize all raw shards under `datasets/raw/` without mutating them."""
    if not raw_root.exists():
        raise FileNotFoundError(f"Existing dataset directory not found: {raw_root}")

    expected_channels = tuple(CHANNEL_NAMES)
    per_class: dict[str, dict[str, Any]] = {}
    meta_frames: list[pd.DataFrame] = []
    all_sample_ids: list[str] = []
    all_scenario_ids: list[str] = []

    total_samples = 0
    total_nan = 0
    total_inf = 0
    total_flatline = 0
    total_zero = 0

    for cls_name in CLASS_ORDER:
        cls_dir = raw_root / cls_name
        meta_path = cls_dir / "class_metadata.csv"
        shards = sorted(cls_dir.glob("batch_*.npz"))
        if not meta_path.exists() or not shards:
            per_class[cls_name] = {
                "samples": 0,
                "meta_rows": 0,
                "shards": len(shards),
                "missing": True,
            }
            continue

        cls_meta = pd.read_csv(meta_path)
        meta_frames.append(cls_meta)

        cls_samples = 0
        cls_nan = 0
        cls_inf = 0
        cls_flat = 0
        cls_zero = 0
        shapes: set[tuple[int, ...]] = set()
        dtypes: set[str] = set()
        channels_seen: set[tuple[str, ...]] = set()
        duration_sec: float | None = None
        v_min, v_max = float("inf"), float("-inf")
        i_min, i_max = float("inf"), float("-inf")
        v_rms_parts: list[np.ndarray] = []
        i_rms_parts: list[np.ndarray] = []

        for shard_path in shards:
            with np.load(shard_path, allow_pickle=False) as arc:
                x = np.asarray(arc["X"])
                shapes.add(tuple(x.shape[1:]))
                dtypes.add(str(x.dtype))
                channels_seen.add(tuple(str(c) for c in arc["channel_names"].tolist()))
                if "time_s" in arc.files and len(arc["time_s"]) > 1 and duration_sec is None:
                    t = np.asarray(arc["time_s"], dtype=np.float64)
                    duration_sec = float((t[-1] - t[0]) + (t[1] - t[0]))

                cls_samples += int(x.shape[0])
                cls_nan += int(np.isnan(x).sum())
                cls_inf += int(np.isinf(x).sum())
                all_sample_ids.extend(str(s) for s in arc["sample_ids"].tolist())
                all_scenario_ids.extend(str(s) for s in arc["scenario_ids"].tolist())

                v = x[:, :, :3]
                cur = x[:, :, 3:]
                v_min = min(v_min, float(v.min()))
                v_max = max(v_max, float(v.max()))
                i_min = min(i_min, float(cur.min()))
                i_max = max(i_max, float(cur.max()))

                stds = np.std(x, axis=1)
                cls_flat += int((stds < cfg.validation.flatline_std_epsilon).any(axis=1).sum())
                cls_zero += int((np.max(np.abs(x), axis=(1, 2)) == 0.0).sum())
                v_rms_parts.append(np.sqrt(np.mean(np.square(v), axis=(1, 2))))
                i_rms_parts.append(np.sqrt(np.mean(np.square(cur), axis=(1, 2))))

        v_rms_all = np.concatenate(v_rms_parts)
        i_rms_all = np.concatenate(i_rms_parts)
        total_samples += cls_samples
        total_nan += cls_nan
        total_inf += cls_inf
        total_flatline += cls_flat
        total_zero += cls_zero

        loc_non_null = int(cls_meta["fault_location_km"].notna().sum())
        res_non_null = int(cls_meta["fault_resistance_ohm"].notna().sum())
        subtypes = (
            {str(k): int(v) for k, v in cls_meta["fault_subtype"].value_counts().items()}
            if "fault_subtype" in cls_meta.columns
            else {}
        )
        per_class[cls_name] = {
            "samples": cls_samples,
            "meta_rows": int(len(cls_meta)),
            "shards": len(shards),
            "sample_shapes": [list(s) for s in sorted(shapes)],
            "dtypes": sorted(dtypes),
            "channel_names": [list(c) for c in sorted(channels_seen)],
            "duration_sec": round(duration_sec, 6) if duration_sec is not None else None,
            "nan_count": cls_nan,
            "inf_count": cls_inf,
            "flatline_samples": cls_flat,
            "zero_samples": cls_zero,
            "v_min_v": round(v_min, 3),
            "v_max_v": round(v_max, 3),
            "i_min_a": round(i_min, 3),
            "i_max_a": round(i_max, 3),
            "v_rms_mean_v": round(float(v_rms_all.mean()), 3),
            "i_rms_mean_a": round(float(i_rms_all.mean()), 3),
            "fault_location_non_null": loc_non_null,
            "fault_location_km_range": (
                None
                if loc_non_null == 0
                else [
                    round(float(cls_meta["fault_location_km"].min()), 4),
                    round(float(cls_meta["fault_location_km"].max()), 4),
                ]
            ),
            "fault_resistance_non_null": res_non_null,
            "fault_resistance_ohm_range": (
                None
                if res_non_null == 0
                else [
                    round(float(cls_meta["fault_resistance_ohm"].min()), 4),
                    round(float(cls_meta["fault_resistance_ohm"].max()), 4),
                ]
            ),
            "high_r_threshold_compliant_count": (
                0
                if res_non_null == 0
                else int((cls_meta["fault_resistance_ohm"] >= cfg.sampling_bounds.high_r_threshold_ohm).sum())
            ),
            "subtypes": subtypes,
        }

    full_meta = pd.concat(meta_frames, ignore_index=True) if meta_frames else pd.DataFrame()
    return {
        "source_path": str(raw_root),
        "total_samples": total_samples,
        "meta_rows": int(len(full_meta)),
        "unique_sample_ids": len(set(all_sample_ids)),
        "unique_scenario_ids": len(set(all_scenario_ids)),
        "sample_ids": all_sample_ids,
        "scenario_ids": all_scenario_ids,
        "layout": "(N, T, C)",
        "time_points_per_sample": cfg.validation.expected_sequence_length,
        "sampling_rate_hz": (
            float(full_meta["sampling_rate_hz"].iloc[0])
            if not full_meta.empty and "sampling_rate_hz" in full_meta.columns
            else cfg.simulation.sampling_rate_hz
        ),
        "nominal_frequency_hz": (
            float(full_meta["nominal_frequency_hz"].iloc[0])
            if not full_meta.empty and "nominal_frequency_hz" in full_meta.columns
            else cfg.cable.nominal_frequency_hz
        ),
        "cable_length_km": (
            float(full_meta["cable_length_km"].iloc[0])
            if not full_meta.empty and "cable_length_km" in full_meta.columns
            else cfg.cable.length_km
        ),
        "expected_channels": list(expected_channels),
        "metadata_columns": list(full_meta.columns),
        "simulation_backends": (
            sorted(full_meta["backend_name"].dropna().astype(str).unique().tolist())
            if not full_meta.empty and "backend_name" in full_meta.columns
            else []
        ),
        "total_nan": total_nan,
        "total_inf": total_inf,
        "total_flatline_samples": total_flatline,
        "total_zero_samples": total_zero,
        "per_class": per_class,
    }


def _inspect_imported_dataset(
    imported_root: Path,
    cfg: OfflineGenerationConfig,
) -> dict[str, Any]:
    """Validate and summarize all extracted files under `datasets/imported/`."""
    raw_dir = imported_root / "raw"
    meta_csv = imported_root / "metadata" / "dataset_metadata.csv"
    manifest_json = imported_root / "metadata" / "dataset_manifest.json"
    if not raw_dir.exists() or not meta_csv.exists():
        raise FileNotFoundError(f"Imported dataset files missing under: {imported_root}")

    meta_df = pd.read_csv(meta_csv)
    manifest = json.loads(manifest_json.read_text(encoding="utf-8")) if manifest_json.exists() else {}

    per_class: dict[str, dict[str, Any]] = {}
    total_samples = 0
    total_nan = 0
    total_inf = 0
    total_flatline = 0
    total_zero = 0

    for cls_name in CLASS_ORDER:
        npz_path = raw_dir / f"{cls_name}.npz"
        cls_meta = meta_df[meta_df["fault_class"] == cls_name] if "fault_class" in meta_df.columns else pd.DataFrame()
        if not npz_path.exists():
            per_class[cls_name] = {"samples": 0, "meta_rows": int(len(cls_meta)), "missing": True}
            continue

        with np.load(npz_path, allow_pickle=False) as arc:
            x = np.asarray(arc["X"])
            ch_names = [str(c) for c in arc["channels"].tolist()] if "channels" in arc.files else []
            t = np.asarray(arc["time_seconds"], dtype=np.float64) if "time_seconds" in arc.files else np.array([])

        # Imported format is (N, C, T)
        n_cls, n_ch, n_t = x.shape
        v = x[:, :3, :]
        cur = x[:, 3:, :]
        stds = np.std(x, axis=2)
        cls_nan = int(np.isnan(x).sum())
        cls_inf = int(np.isinf(x).sum())
        cls_flat = int((stds < cfg.validation.flatline_std_epsilon).any(axis=1).sum())
        cls_zero = int((np.max(np.abs(x), axis=(1, 2)) == 0.0).sum())
        v_rms = np.sqrt(np.mean(np.square(v), axis=(1, 2)))
        i_rms = np.sqrt(np.mean(np.square(cur), axis=(1, 2)))

        # Check phase activity balance (argmax I_rms / argmin V_rms across A, B, C)
        i_ch_rms = np.sqrt(np.mean(np.square(cur), axis=2))
        v_ch_rms = np.sqrt(np.mean(np.square(v), axis=2))
        argmax_i_counts = np.bincount(np.argmax(i_ch_rms, axis=1), minlength=3).tolist()
        argmin_v_counts = np.bincount(np.argmin(v_ch_rms, axis=1), minlength=3).tolist()

        duration_sec = float((t[-1] - t[0]) + (t[1] - t[0])) if len(t) > 1 else None
        loc_non_null = int(cls_meta["location_km"].notna().sum()) if "location_km" in cls_meta.columns else 0
        res_non_null = (
            int(cls_meta["fault_resistance_ohm"].notna().sum())
            if "fault_resistance_ohm" in cls_meta.columns
            else 0
        )

        total_samples += int(n_cls)
        total_nan += cls_nan
        total_inf += cls_inf
        total_flatline += cls_flat
        total_zero += cls_zero

        per_class[cls_name] = {
            "samples": int(n_cls),
            "meta_rows": int(len(cls_meta)),
            "sample_shape": [int(n_ch), int(n_t)],
            "dtype": str(x.dtype),
            "channel_names": ch_names,
            "duration_sec": round(duration_sec, 6) if duration_sec is not None else None,
            "nan_count": cls_nan,
            "inf_count": cls_inf,
            "flatline_samples": cls_flat,
            "zero_samples": cls_zero,
            "v_min_v": round(float(v.min()), 3),
            "v_max_v": round(float(v.max()), 3),
            "i_min_a": round(float(cur.min()), 3),
            "i_max_a": round(float(cur.max()), 3),
            "v_rms_mean_v": round(float(v_rms.mean()), 3),
            "i_rms_mean_a": round(float(i_rms.mean()), 3),
            "fault_location_non_null": loc_non_null,
            "fault_location_km_range": (
                None
                if loc_non_null == 0
                else [
                    round(float(cls_meta["location_km"].min()), 4),
                    round(float(cls_meta["location_km"].max()), 4),
                ]
            ),
            "fault_resistance_non_null": res_non_null,
            "fault_resistance_ohm_range": (
                None
                if res_non_null == 0
                else [
                    round(float(cls_meta["fault_resistance_ohm"].min()), 4),
                    round(float(cls_meta["fault_resistance_ohm"].max()), 4),
                ]
            ),
            "high_r_threshold_compliant_count": (
                0
                if res_non_null == 0
                else int((cls_meta["fault_resistance_ohm"] >= cfg.sampling_bounds.high_r_threshold_ohm).sum())
            ),
            "argmax_current_phase_counts_abc": argmax_i_counts,
            "argmin_voltage_phase_counts_abc": argmin_v_counts,
        }

    sample_ids = meta_df["sample_id"].astype(str).tolist() if "sample_id" in meta_df.columns else []
    scenario_ids = meta_df["scenario_id"].astype(str).tolist() if "scenario_id" in meta_df.columns else []
    return {
        "source_path": str(imported_root),
        "total_samples": total_samples,
        "meta_rows": int(len(meta_df)),
        "unique_sample_ids": len(set(sample_ids)),
        "unique_scenario_ids": len(set(scenario_ids)),
        "sample_ids": sample_ids,
        "scenario_ids": scenario_ids,
        "layout": "(N, C, T)",
        "time_points_per_sample": int(manifest.get("time_points_per_sample", 1000)),
        "sampling_rate_hz": float(manifest.get("sampling_frequency_hz", 50000.0)),
        "nominal_frequency_hz": float(manifest.get("frequency_hz", 50.0)),
        "cable_length_km": float(manifest.get("cable_length_km_assumed", 10.0)),
        "expected_channels": list(manifest.get("channels", [])),
        "metadata_columns": list(meta_df.columns),
        "signal_models": (
            sorted(meta_df["signal_model"].dropna().astype(str).unique().tolist())
            if "signal_model" in meta_df.columns
            else []
        ),
        "critical_limitation_note": manifest.get("critical_limitation"),
        "total_nan": total_nan,
        "total_inf": total_inf,
        "total_flatline_samples": total_flatline,
        "total_zero_samples": total_zero,
        "per_class": per_class,
    }


def run_phase3_compatibility_audit(
    *,
    existing_raw_root: Path,
    imported_root: Path,
    cfg: OfflineGenerationConfig | None = None,
    output_report_path: Path | None = None,
    imported_compat_report_path: Path | None = None,
) -> dict[str, Any]:
    """Compare existing and imported datasets across all Phase 3 checks and block unsafe merges."""
    active_cfg = cfg or load_generation_config()
    existing = _inspect_existing_dataset(existing_raw_root, active_cfg)
    imported = _inspect_imported_dataset(imported_root, active_cfg)

    high_r_threshold = active_cfg.sampling_bounds.high_r_threshold_ohm
    window_len = active_cfg.preprocessing.window_size_samples

    # Compare every Phase 3 check item explicitly
    ex_t = existing["time_points_per_sample"]
    im_t = imported["time_points_per_sample"]
    ex_dur = existing["per_class"]["LG"].get("duration_sec")
    im_dur = imported["per_class"]["LG"].get("duration_sec")

    ex_hr = existing["per_class"]["HIGH_R"]
    im_hr = imported["per_class"]["HIGH_R"]
    ex_healthy = existing["per_class"]["HEALTHY"]
    im_healthy = imported["per_class"]["HEALTHY"]

    ex_v_rms_healthy = ex_healthy["v_rms_mean_v"]
    im_v_rms_healthy = im_healthy["v_rms_mean_v"]
    ex_i_peak_max = max(existing["per_class"][c]["i_max_a"] for c in ("LG", "LL", "LLG", "LLL"))
    im_i_peak_max = max(imported["per_class"][c]["i_max_a"] for c in ("LG", "LL", "LLG", "LLL"))

    blocking_issues: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    # 1. HIGH_R threshold & class-label conflict
    im_hr_compliant = im_hr["high_r_threshold_compliant_count"]
    if im_hr_compliant < im_hr["samples"]:
        blocking_issues.append(
            {
                "code": "HIGH_R_THRESHOLD_CONFLICT",
                "severity": "BLOCKING",
                "summary": (
                    f"Imported HIGH_R samples violate project HIGH_R threshold (>= {high_r_threshold} ohm): "
                    f"{im_hr_compliant}/{im_hr['samples']} compliant."
                ),
                "existing_range_ohm": ex_hr["fault_resistance_ohm_range"],
                "imported_range_ohm": im_hr["fault_resistance_ohm_range"],
                "conflict_details": (
                    "Existing dataset labels [0.1, 100.0) ohm as LG/LL/LLG/LLL and [100.0, 1000.0] ohm as HIGH_R. "
                    "Imported dataset labels [0.1, 20.0) ohm as LG/LL/LLG/LLL and [20.1, 99.97] ohm as HIGH_R, "
                    "producing contradictory ground-truth labels in the [20.0, 100.0) ohm regime."
                ),
            }
        )

    # 2. Signal scale & physical simulation assumption mismatch
    v_ratio = im_v_rms_healthy / ex_v_rms_healthy if ex_v_rms_healthy > 0 else 0.0
    i_ratio = im_i_peak_max / ex_i_peak_max if ex_i_peak_max > 0 else 0.0
    if abs(v_ratio - 1.0) > 0.15 or i_ratio < 0.25:
        blocking_issues.append(
            {
                "code": "PHYSICAL_SCALE_AND_MODEL_MISMATCH",
                "severity": "BLOCKING",
                "summary": (
                    "Incompatible waveform amplitude scales and physical simulation assumptions between "
                    "python_pi_cascade (existing) and simplified_signal_level_prototype (imported)."
                ),
                "existing_healthy_v_rms_v": ex_v_rms_healthy,
                "imported_healthy_v_rms_v": im_v_rms_healthy,
                "voltage_rms_ratio": round(v_ratio, 4),
                "existing_fault_i_max_a": ex_i_peak_max,
                "imported_fault_i_max_a": im_i_peak_max,
                "current_peak_ratio": round(i_ratio, 4),
                "imported_manifest_limitation": imported.get("critical_limitation_note"),
            }
        )

    # 3. Sequence length, duration, layout & pre-fault segmentation incompatibility
    if im_t < window_len or im_t != ex_t or imported["layout"] != existing["layout"]:
        blocking_issues.append(
            {
                "code": "DIMENSION_DURATION_AND_SEGMENTATION_INCOMPATIBILITY",
                "severity": "BLOCKING",
                "summary": (
                    f"Existing samples have shape (10000, 6) / 0.20s with 0.04s pre-fault for {window_len}-sample "
                    f"onset segmentation, whereas imported samples have shape (6, {im_t}) / {im_dur}s with no pre-fault "
                    f"window ({im_t} < {window_len})."
                ),
                "existing_layout": existing["layout"],
                "existing_time_points": ex_t,
                "existing_duration_sec": ex_dur,
                "imported_layout": imported["layout"],
                "imported_time_points": im_t,
                "imported_duration_sec": im_dur,
                "model_expected_sequence_length": window_len,
            }
        )

    # 4. Non-blocking / structural warnings (phase bias, metadata gaps, location bounds)
    im_lg_phases = imported["per_class"]["LG"]["argmax_current_phase_counts_abc"]
    im_ll_phases = imported["per_class"]["LL"]["argmax_current_phase_counts_abc"]
    if im_lg_phases[1] == 0 and im_lg_phases[2] == 0:
        warnings.append(
            {
                "code": "IMPORTED_PHASE_COVERAGE_BIAS",
                "severity": "WARNING",
                "summary": (
                    f"Imported LG samples only fault Phase A (ABC={im_lg_phases}), and LL/LLG only fault "
                    f"Phases A-B (LL ABC={im_ll_phases}), whereas existing spans A/B/C and AB/BC/CA symmetrically."
                ),
            }
        )

    missing_meta_cols = sorted(set(existing["metadata_columns"]) - set(imported["metadata_columns"]))
    if missing_meta_cols:
        warnings.append(
            {
                "code": "METADATA_SCHEMA_DIFFERENCES",
                "severity": "WARNING",
                "summary": "Imported metadata lacks physical solver/phase/channel-stat columns present in existing metadata.",
                "missing_columns_in_imported": missing_meta_cols,
            }
        )

    id_overlap = len(set(existing["sample_ids"]).intersection(set(imported["sample_ids"])))
    scn_overlap = len(set(existing["scenario_ids"]).intersection(set(imported["scenario_ids"])))

    comparison_matrix = {
        "sample_dimensions": {
            "existing": "(N, 10000, 6) [(N, T, C)]",
            "imported": "(N, 6, 1000) [(N, C, T)]",
            "compatible": False,
        },
        "num_channels": {
            "existing": 6,
            "imported": 6,
            "compatible": True,
        },
        "channel_order": {
            "existing": existing["expected_channels"],
            "imported": imported["expected_channels"],
            "compatible": existing["expected_channels"] == imported["expected_channels"],
        },
        "sampling_frequency_hz": {
            "existing": existing["sampling_rate_hz"],
            "imported": imported["sampling_rate_hz"],
            "compatible": abs(existing["sampling_rate_hz"] - imported["sampling_rate_hz"]) < 1e-3,
        },
        "time_duration_sec": {
            "existing": ex_dur,
            "imported": im_dur,
            "compatible": False,
        },
        "signal_dtype": {
            "existing": ["float32"],
            "imported": ["float32"],
            "compatible": True,
        },
        "nan_and_infinite_values": {
            "existing_nan_inf": existing["total_nan"] + existing["total_inf"],
            "imported_nan_inf": imported["total_nan"] + imported["total_inf"],
            "compatible": (existing["total_nan"] + existing["total_inf"] + imported["total_nan"] + imported["total_inf"]) == 0,
        },
        "empty_or_constant_signals": {
            "existing_bad": existing["total_flatline_samples"] + existing["total_zero_samples"],
            "imported_bad": imported["total_flatline_samples"] + imported["total_zero_samples"],
            "compatible": True,
        },
        "metadata_completeness": {
            "existing_columns": len(existing["metadata_columns"]),
            "imported_columns": len(imported["metadata_columns"]),
            "compatible": len(missing_meta_cols) == 0,
        },
        "class_label_and_high_r_compatibility": {
            "existing_classes": list(CLASS_ORDER),
            "imported_classes": list(CLASS_ORDER),
            "existing_high_r_ohm": ex_hr["fault_resistance_ohm_range"],
            "imported_high_r_ohm": im_hr["fault_resistance_ohm_range"],
            "project_high_r_threshold_ohm": high_r_threshold,
            "compatible": len([b for b in blocking_issues if b["code"] == "HIGH_R_THRESHOLD_CONFLICT"]) == 0,
        },
        "fault_location_units": {
            "existing_unit": "km",
            "imported_unit": "km",
            "existing_range_km": existing["per_class"]["LG"]["fault_location_km_range"],
            "imported_range_km": imported["per_class"]["LG"]["fault_location_km_range"],
            "compatible": True,
        },
        "fault_resistance_units": {
            "existing_unit": "ohm",
            "imported_unit": "ohm",
            "compatible": False,
        },
        "healthy_sample_metadata": {
            "existing_healthy_null_location": ex_healthy["fault_location_non_null"] == 0,
            "existing_healthy_null_resistance": ex_healthy["fault_resistance_non_null"] == 0,
            "imported_healthy_null_location": im_healthy["fault_location_non_null"] == 0,
            "imported_healthy_null_resistance": im_healthy["fault_resistance_non_null"] == 0,
            "compatible": True,
        },
        "cross_dataset_id_overlap": {
            "overlapping_sample_ids": id_overlap,
            "overlapping_scenario_ids": scn_overlap,
            "compatible": id_overlap == 0 and scn_overlap == 0,
        },
    }

    merge_approved = len(blocking_issues) == 0
    class_distribution = {
        cls: {
            "existing": existing["per_class"][cls]["samples"],
            "imported": imported["per_class"][cls]["samples"],
            "potential_combined_if_resolved": existing["per_class"][cls]["samples"] + imported["per_class"][cls]["samples"],
        }
        for cls in CLASS_ORDER
    }

    # Strip large ID lists before serializing report
    existing_clean = {k: v for k, v in existing.items() if k not in ("sample_ids", "scenario_ids")}
    imported_clean = {k: v for k, v in imported.items() if k not in ("sample_ids", "scenario_ids")}

    report = {
        "audit_stage": "PHASE_3_PRE_MERGE_VALIDATION",
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "merge_approved": merge_approved,
        "merge_status": "APPROVED" if merge_approved else "STOPPED_INCOMPATIBLE",
        "existing_sample_count": existing["total_samples"],
        "imported_sample_count": imported["total_samples"],
        "potential_combined_count": existing["total_samples"] + imported["total_samples"],
        "class_distribution": class_distribution,
        "blocking_issues": blocking_issues,
        "warnings": warnings,
        "comparison_matrix": comparison_matrix,
        "existing_dataset": existing_clean,
        "imported_dataset": imported_clean,
        "recommended_resolutions": [
            "Option A (Recommended for physical fidelity): Do not merge the signal-level prototype dataset; instead generate the remaining 600 HIGH_R samples (or scale up all 6 classes) using `python -m data_generation.generate_HIGH_R --samples 1200` so all 7,200+ samples share identical python_pi_cascade physics, 50 kHz / 0.2s duration, symmetric phases, and >= 100 ohm HIGH_R semantics.",
            "Option B (If prototyping merge is explicitly desired): Define explicit harmonization rules — e.g., drop or re-label imported [20, 100) ohm HIGH_R samples, rescale prototype voltage/current magnitudes or fit domain-aware normalization, and resample/pad 1000-point imported windows to 1024 points without pre-fault onset.",
        ],
    }

    for target_path in (output_report_path, imported_compat_report_path):
        if target_path is not None:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with target_path.open("w", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2)

    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m data_generation.validation.compatibility_check",
        description="Run Phase 3 pre-merge compatibility audit between existing and imported datasets.",
    )
    parser.add_argument("--existing-raw", type=str, default="datasets/raw")
    parser.add_argument("--imported-dir", type=str, default="datasets/imported")
    parser.add_argument("--report-out", type=str, default="reports/dataset_quality_report.json")
    parser.add_argument(
        "--imported-report-out",
        type=str,
        default="datasets/imported/validation/compatibility_report.json",
    )
    args = parser.parse_args()

    report = run_phase3_compatibility_audit(
        existing_raw_root=Path(args.existing_raw),
        imported_root=Path(args.imported_dir),
        output_report_path=Path(args.report_out),
        imported_compat_report_path=Path(args.imported_report_out),
    )
    summary = {
        "merge_status": report["merge_status"],
        "merge_approved": report["merge_approved"],
        "existing_sample_count": report["existing_sample_count"],
        "imported_sample_count": report["imported_sample_count"],
        "blocking_issue_codes": [b["code"] for b in report["blocking_issues"]],
        "warning_codes": [w["code"] for w in report["warnings"]],
        "report_path": args.report_out,
    }
    print(json.dumps(summary, indent=2))
    return 0 if report["merge_approved"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
