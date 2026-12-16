"""Unit tests for Phase 3 pre-merge dataset compatibility audit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_generation.config import load_generation_config
from data_generation.utils.metadata import CLASS_ORDER
from data_generation.validation.compatibility_check import run_phase3_compatibility_audit


def _build_dummy_existing(root: Path, *, samples_per_class: int = 2) -> None:
    t = np.arange(10000, dtype=np.float32) / 50000.0
    for cls_idx, cls_name in enumerate(CLASS_ORDER):
        cls_dir = root / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        # Healthy ~6000 V RMS, faults higher current
        x = np.zeros((samples_per_class, 10000, 6), dtype=np.float32)
        for i in range(samples_per_class):
            for ph in range(3):
                x[i, :, ph] = 8500.0 * np.sin(2 * np.pi * 50.0 * t - ph * 2 * np.pi / 3)
                amp_i = 350.0 if cls_name in ("HEALTHY", "HIGH_R") else 3500.0
                x[i, :, 3 + ph] = amp_i * np.sin(2 * np.pi * 50.0 * t - ph * 2 * np.pi / 3)

        sids = [f"{cls_name}_{i:05d}" for i in range(samples_per_class)]
        scids = [f"scn-ex-{cls_name}-{i}" for i in range(samples_per_class)]
        locs = np.full((samples_per_class,), np.nan if cls_name == "HEALTHY" else 5.0, dtype=np.float32)
        np.savez_compressed(
            cls_dir / "batch_0000.npz",
            X=x,
            time_s=t,
            sample_ids=np.asarray(sids),
            scenario_ids=np.asarray(scids),
            y_class=np.full((samples_per_class,), cls_idx, dtype=np.int64),
            y_distance_km=locs,
            channel_names=np.asarray(["Va", "Vb", "Vc", "Ia", "Ib", "Ic"]),
        )
        res = np.nan if cls_name == "HEALTHY" else (250.0 if cls_name == "HIGH_R" else 5.0)
        pd.DataFrame(
            {
                "sample_id": sids,
                "scenario_id": scids,
                "operating_class": [cls_name] * samples_per_class,
                "fault_location_km": [None if cls_name == "HEALTHY" else 5.0] * samples_per_class,
                "fault_resistance_ohm": [None if cls_name == "HEALTHY" else res] * samples_per_class,
                "sampling_rate_hz": [50000.0] * samples_per_class,
                "nominal_frequency_hz": [50.0] * samples_per_class,
                "cable_length_km": [10.0] * samples_per_class,
                "backend_name": ["python_pi_cascade"] * samples_per_class,
                "fault_subtype": [cls_name] * samples_per_class,
            }
        ).to_csv(cls_dir / "class_metadata.csv", index=False)


def _build_dummy_imported(
    root: Path,
    *,
    samples_per_class: int = 2,
    high_r_ohm: float = 50.0,
    n_time: int = 1000,
    i_fault_amp: float = 400.0,
) -> None:
    raw_dir = root / "raw"
    meta_dir = root / "metadata"
    raw_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    t = np.arange(n_time, dtype=np.float32) / 50000.0

    rows = []
    for cls_name in CLASS_ORDER:
        x = np.zeros((samples_per_class, 6, n_time), dtype=np.float32)
        for i in range(samples_per_class):
            for ph in range(3):
                x[i, ph, :] = 6350.0 * np.sin(2 * np.pi * 50.0 * t - ph * 2 * np.pi / 3)
                amp_i = 180.0 if cls_name in ("HEALTHY", "HIGH_R") else i_fault_amp
                x[i, 3 + ph, :] = amp_i * np.sin(2 * np.pi * 50.0 * t - ph * 2 * np.pi / 3)
            rows.append(
                {
                    "sample_id": f"IMP_{cls_name}_{i:04d}",
                    "scenario_id": f"IMP_SCN_{cls_name}_{i:04d}",
                    "fault_class": cls_name,
                    "location_km": None if cls_name == "HEALTHY" else 4.0,
                    "fault_resistance_ohm": (
                        None
                        if cls_name == "HEALTHY"
                        else (high_r_ohm if cls_name == "HIGH_R" else 5.0)
                    ),
                    "signal_model": "simplified_signal_level_prototype",
                }
            )
        np.savez_compressed(
            raw_dir / f"{cls_name}.npz",
            X=x,
            channels=np.asarray(["Va", "Vb", "Vc", "Ia", "Ib", "Ic"]),
            time_seconds=t,
        )

    pd.DataFrame(rows).to_csv(meta_dir / "dataset_metadata.csv", index=False)
    (meta_dir / "dataset_manifest.json").write_text(
        json.dumps(
            {
                "channels": ["Va", "Vb", "Vc", "Ia", "Ib", "Ic"],
                "sampling_frequency_hz": 50000,
                "frequency_hz": 50.0,
                "time_points_per_sample": n_time,
                "cable_length_km_assumed": 10,
                "critical_limitation": "prototype",
            }
        ),
        encoding="utf-8",
    )


@pytest.mark.unit
def test_phase3_audit_blocks_incompatible_prototype_dataset(tmp_path: Path) -> None:
    """Verify Phase 3 audit detects HIGH_R threshold, scale, and duration incompatibilities."""
    ex_root = tmp_path / "existing_raw"
    imp_root = tmp_path / "imported"
    report_out = tmp_path / "reports" / "quality.json"
    _build_dummy_existing(ex_root)
    _build_dummy_imported(imp_root, high_r_ohm=50.0, n_time=1000, i_fault_amp=400.0)

    report = run_phase3_compatibility_audit(
        existing_raw_root=ex_root,
        imported_root=imp_root,
        cfg=load_generation_config(),
        output_report_path=report_out,
    )
    assert report["merge_approved"] is False
    assert report["merge_status"] == "STOPPED_INCOMPATIBLE"
    codes = {issue["code"] for issue in report["blocking_issues"]}
    assert "HIGH_R_THRESHOLD_CONFLICT" in codes
    assert "PHYSICAL_SCALE_AND_MODEL_MISMATCH" in codes
    assert "DIMENSION_DURATION_AND_SEGMENTATION_INCOMPATIBILITY" in codes
    assert report_out.exists()
