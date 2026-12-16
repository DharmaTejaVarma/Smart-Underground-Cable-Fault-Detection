"""Tests for offline development-time synthetic dataset generation, validation, and splitting."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_generation.config import load_generation_config
from data_generation.generate_HEALTHY import generate_HEALTHY_dataset
from data_generation.generate_HIGH_R import generate_HIGH_R_dataset
from data_generation.generate_LG import generate_LG_dataset
from data_generation.generate_LL import generate_LL_dataset
from data_generation.generate_LLG import generate_LLG_dataset
from data_generation.generate_LLL import generate_LLL_dataset
from data_generation.generate_dataset import (
    _build_class_scenarios,
    generate_class_dataset,
    run_post_generation_pipeline,
)
from data_generation.simulation_engine.base_engine import CHANNEL_NAMES, OperatingClass
from data_generation.simulation_engine.python_engine import select_simulation_engine
from data_generation.validation.signal_validator import OfflineSignalValidator
from src.models.deep_learning.train import load_approved_splits


def _build_temp_config(tmp_path: Path):
    cfg = load_generation_config()
    cfg.dataset.output_root = str(tmp_path / "datasets")
    cfg.dataset.samples_per_class = 4
    cfg.dataset.batch_shard_size = 2
    cfg.dataset.workers = 1
    return cfg


def test_offline_generation_config_defaults() -> None:
    """Verify documented 11 kV 10 km 50 kHz defaults and configurable HIGH_R threshold."""
    cfg = load_generation_config()
    assert cfg.cable.length_km == 10.0
    assert cfg.cable.rated_voltage_kv == 11.0
    assert cfg.cable.nominal_frequency_hz == 50.0
    assert cfg.simulation.sampling_rate_hz == 50000.0
    assert cfg.dataset.samples_per_class == 1200
    assert cfg.sampling_bounds.high_r_threshold_ohm == 100.0


def test_signal_validator_rejects_corrupted_or_mislabeled_waveforms() -> None:
    """Ensure validator strictly rejects NaNs, flatlines, HEALTHY faults, and invalid HIGH_R."""
    cfg = load_generation_config()
    validator = OfflineSignalValidator(cfg)
    engine = select_simulation_engine("python_pi_cascade")

    healthy_scenario = _build_class_scenarios(
        OperatingClass.HEALTHY, num_samples=1, class_seed=42, cfg=cfg
    )[0]
    healthy_req = healthy_scenario.to_simulation_request()
    healthy_res = engine.run(healthy_req)

    ok, reasons, _ = validator.validate_sample(healthy_scenario, healthy_req, healthy_res)
    assert ok and not reasons

    # Corrupt with NaN -> must fail validation cleanly
    nan_res = copy.deepcopy(healthy_res)
    bad_va = np.array(nan_res.va, copy=True)
    bad_va[100] = np.nan
    nan_res.va = bad_va
    ok_nan, reasons_nan, _ = validator.validate_sample(healthy_scenario, healthy_req, nan_res)
    assert not ok_nan
    assert any("NaN" in r or "finite" in r.lower() for r in reasons_nan)

    # Flatlined channel -> must fail validation cleanly
    flat_res = copy.deepcopy(healthy_res)
    flat_res.ia = np.zeros_like(flat_res.ia)
    ok_flat, reasons_flat, _ = validator.validate_sample(healthy_scenario, healthy_req, flat_res)
    assert not ok_flat
    assert len(reasons_flat) >= 1

    # HIGH_R scenario paired with wrong resistance threshold -> must reject
    high_r_scenario = _build_class_scenarios(
        OperatingClass.HIGH_R, num_samples=1, class_seed=99, cfg=cfg
    )[0]
    high_r_req = high_r_scenario.to_simulation_request()
    high_r_res = engine.run(high_r_req)
    low_r_scenario = high_r_scenario.model_copy(deep=True)
    low_r_scenario.label.fault_resistance_ohm = 5.0
    ok_hr, reasons_hr, _ = validator.validate_sample(low_r_scenario, high_r_req, high_r_res)
    assert not ok_hr
    assert any("threshold" in r.lower() or "HIGH_R" in r for r in reasons_hr)


@pytest.mark.integration
def test_per_class_generators_resume_and_full_pipeline(tmp_path: Path) -> None:
    """Verify all 6 class scripts, resume deduplication, splits, validation, and Health masking."""
    cfg = _build_temp_config(tmp_path)
    ds_root = Path(cfg.dataset.output_root)

    # Exercise all 6 individual generator modules cleanly
    for fn in (
        generate_HEALTHY_dataset,
        generate_LG_dataset,
        generate_LL_dataset,
        generate_LLG_dataset,
        generate_LLL_dataset,
        generate_HIGH_R_dataset,
    ):
        summary = fn(cfg=cfg, samples=4, workers=1, datasets_root=ds_root)
        assert summary["accepted_count"] == 4
        assert summary["rejected_count"] == 0

    # Resume check on LG without --no-resume must skip already generated samples (0 duplicates)
    resumed = generate_class_dataset(
        OperatingClass.LG,
        cfg=cfg,
        samples=4,
        resume=True,
        workers=1,
        datasets_root=ds_root,
    )
    assert resumed["accepted_count"] == 4
    lg_meta = pd.read_csv(ds_root / "raw" / "LG" / "class_metadata.csv")
    assert len(lg_meta) == 4
    assert lg_meta["sample_id"].nunique() == 4

    # Verify HEALTHY metadata nulls and HIGH_R threshold compliance
    healthy_meta = pd.read_csv(ds_root / "raw" / "HEALTHY" / "class_metadata.csv")
    assert healthy_meta["fault_location_km"].isna().all()
    assert healthy_meta["fault_resistance_ohm"].isna().all()

    high_r_meta = pd.read_csv(ds_root / "raw" / "HIGH_R" / "class_metadata.csv")
    assert (high_r_meta["fault_resistance_ohm"] >= cfg.sampling_bounds.high_r_threshold_ohm).all()

    # Run combined validation, preprocessing, grouped splits, metadata, and plots
    pipeline_out = run_post_generation_pipeline(cfg, datasets_root=ds_root)
    val_rep = pipeline_out["validation_report"]
    assert val_rep["validation_passed"] is True
    assert val_rep["accepted_samples"] == 24
    assert val_rep["rejected_samples"] == 0
    assert val_rep["split_leakage_count"] == 0

    # Verify required directories & artifacts
    assert (ds_root / "metadata" / "dataset_metadata.csv").exists()
    assert (ds_root / "metadata" / "class_distribution.csv").exists()
    manifest = json.loads((ds_root / "metadata" / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_accepted_samples"] == 24

    assert (ds_root / "validation" / "validation_report.json").exists()
    assert (ds_root / "validation" / "rejected_samples.csv").exists()
    assert (ds_root / "plots" / "class_distribution" / "class_distribution.png").exists()
    assert (ds_root / "plots" / "signal_quality" / "signal_quality_summary.png").exists()
    for cls_name in ("LG", "LL", "LLG", "LLL", "HIGH_R", "HEALTHY"):
        assert (ds_root / "plots" / "waveform_examples" / f"{cls_name}_example.png").exists()

    # Verify processed splits load seamlessly via load_approved_splits & HEALTHY has NaN distance
    splits = load_approved_splits(ds_root / "processed")
    assert set(splits.keys()) == {"train", "val", "test"}
    for bundle in splits.values():
        assert bundle.X_processed is not None
        assert bundle.X_processed.ndim == 3 and bundle.X_processed.shape[-1] == len(CHANNEL_NAMES)
        healthy_mask = np.asarray([op == "HEALTHY" for op in bundle.operating_classes])
        if np.any(healthy_mask):
            assert np.all(np.isnan(bundle.y_distance_km[healthy_mask]))
