"""Tests for Phase 6 dataset loader, grouped splitter, train-only balancer, exporter, and reports."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy.orm import Session

from src.core.config import DEFAULT_CONFIG_PATH, AppSettings, load_settings
from src.core.exceptions import DomainValidationError
from src.dataset import (
    OPERATING_CLASS_ORDER,
    BalancingConfig,
    BatchScenarioConfig,
    DatasetBalancer,
    DatasetExportConfig,
    DatasetExporter,
    DatasetLoader,
    DatasetSplitConfig,
    DatasetSplitter,
    ManagedDatasetBundle,
    ScenarioBatchGenerator,
    format_six_class_distribution,
    from_simulation_results,
)
from src.db.repositories import DatasetRecordRepository
from src.preprocessing import PreprocessingPipeline, PreprocessingPipelineConfig
from src.simulation import OperatingClass, SimulationService


@pytest.fixture(scope="module")
def simulated_imbalanced_bundle(tmp_path_factory: pytest.TempPathFactory) -> ManagedDatasetBundle:
    """Create a real 30-sample imbalanced 6-class simulation bundle with near-duplicate pairs."""
    tmp_dir = tmp_path_factory.mktemp("phase6_sim_bundle")
    settings = load_settings(
        config_path=DEFAULT_CONFIG_PATH,
        env_file=tmp_dir / ".env.missing",
        project_root=tmp_dir,
    )
    gen = ScenarioBatchGenerator(settings)
    cfg = BatchScenarioConfig.from_app_settings(
        settings,
        batch_name="phase6_imbalanced_30",
        total_samples=30,
        random_seed=42,
        class_distribution_mode="counts",
        class_counts={
            OperatingClass.HEALTHY: 6,
            OperatingClass.LG: 8,
            OperatingClass.LL: 4,
            OperatingClass.LLG: 4,
            OperatingClass.LLL: 4,
            OperatingClass.HIGH_R: 4,
        },
    )
    batch = gen.generate(cfg)
    pairs, report = gen.execute_simulations(
        batch,
        simulation_service=SimulationService(settings),
        adapter="python",
        save_sim_configs=False,
    )
    assert report.succeeded == 30
    loaded = from_simulation_results(pairs, dataset_name="phase6_cable_dataset")

    # Run Phase 5 preprocessing to produce processed arrays alongside raw arrays.
    prep_cfg = PreprocessingPipelineConfig.from_app_settings(settings)
    prep_res = PreprocessingPipeline(prep_cfg, settings=settings).run(
        loaded, output_dir=tmp_dir / "prep_out"
    )
    loader = DatasetLoader()
    # Combine processed splits back into a full bundle with both raw segments & processed arrays
    # or wrap full raw waveforms + segmented processed waveforms for loader/splitter testing.
    raw_bundle = loader.load_raw(
        prep_res.saved_paths["raw_dataset_npz"],
        manifest_path=prep_res.saved_paths["raw_manifest_csv"],
        dataset_name="phase6_cable_dataset",
    )
    return raw_bundle


@pytest.mark.integration
def test_dataset_loader_reads_raw_processed_and_sample_by_id(
    test_settings: AppSettings,
    simulated_imbalanced_bundle: ManagedDatasetBundle,
    tmp_path: Path,
) -> None:
    """Verify DatasetLoader reads raw, processed, and single samples by sample_id."""
    loader = DatasetLoader()
    bundle = simulated_imbalanced_bundle

    dist = bundle.class_distribution()
    assert set(dist.keys()) == {op.value for op in OPERATING_CLASS_ORDER}
    assert dist["LG"] == 8
    assert dist["HEALTHY"] == 6

    formatted = format_six_class_distribution(bundle)
    assert formatted["LG"]["count"] == 8

    # Sample-ID lookup for a HEALTHY sample preserves null fault distance & resistance.
    healthy_id = next(
        sid
        for sid, op in zip(bundle.sample_ids, bundle.operating_classes, strict=True)
        if op == OperatingClass.HEALTHY.value
    )
    healthy_sample = bundle.get_sample_by_id(healthy_id)
    assert healthy_sample.operating_class == "HEALTHY"
    assert healthy_sample.fault_location_km is None
    assert healthy_sample.fault_resistance_ohm is None
    assert healthy_sample.raw_waveform is not None
    assert healthy_sample.raw_waveform.shape == (10000, 6)

    # Sample-ID lookup for a faulted sample preserves non-null distance & resistance.
    lg_id = next(
        sid
        for sid, op in zip(bundle.sample_ids, bundle.operating_classes, strict=True)
        if op == OperatingClass.LG.value
    )
    lg_sample = bundle.get_sample_by_id(lg_id)
    assert lg_sample.operating_class == "LG"
    assert lg_sample.fault_location_km is not None
    assert lg_sample.fault_resistance_ohm is not None

    # Save individual sample .npz & manifest and test read_sample_from_disk
    samples_dir = tmp_path / "disk_samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(samples_dir / f"{healthy_id}.npz", waveforms=healthy_sample.raw_waveform)
    manifest_csv = tmp_path / "manifest.csv"
    bundle.manifest_df.to_csv(manifest_csv, index=False)

    disk_sample = loader.read_sample_from_disk(
        healthy_id,
        manifest_path=manifest_csv,
        raw_samples_dir=samples_dir,
    )
    assert disk_sample.sample_id == healthy_id
    assert disk_sample.fault_location_km is None
    assert disk_sample.raw_waveform is not None
    assert np.allclose(disk_sample.raw_waveform, healthy_sample.raw_waveform)


@pytest.mark.unit
def test_grouped_splitter_prevents_scenario_and_near_duplicate_leakage(
    simulated_imbalanced_bundle: ManagedDatasetBundle,
) -> None:
    """Verify grouped splitting keeps identical/near-identical scenarios in one split."""
    bundle = simulated_imbalanced_bundle

    # 1. Parameter-cluster anti-leakage test: inject a near-duplicate sample of an LG scenario
    # (distance shifted by only 0.02 km, resistance by +0.05 ohm) -> must stay in the same split!
    lg_idx = next(
        i for i, op in enumerate(bundle.operating_classes) if op == OperatingClass.LG.value
    )
    dup_bundle = bundle.slice_by_indices(list(range(len(bundle.sample_ids))) + [lg_idx])
    dup_pos = len(dup_bundle.sample_ids) - 1
    dup_bundle.sample_ids[dup_pos] = f"{bundle.sample_ids[lg_idx]}_neardup"
    dup_bundle.manifest_df.at[dup_pos, "scenario_id"] = dup_bundle.sample_ids[dup_pos]
    orig_dist = float(dup_bundle.y_distance_km[lg_idx])
    # Shift by tiny amount within same 0.25 km cluster (keep inside (0, 10)).
    near_dist = min(9.99, (int(orig_dist / 0.25) * 0.25) + 0.12)
    dup_bundle.y_distance_km[lg_idx] = (int(orig_dist / 0.25) * 0.25) + 0.10
    dup_bundle.y_distance_km[dup_pos] = near_dist
    dup_bundle.manifest_df.at[lg_idx, "fault_location_km"] = dup_bundle.y_distance_km[lg_idx]
    dup_bundle.manifest_df.at[dup_pos, "fault_location_km"] = near_dist

    split_cfg = DatasetSplitConfig(
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        group_by="parameter_cluster",
        distance_bin_km=0.25,
        random_seed=42,
    )
    res_a = DatasetSplitter(split_cfg).split(dup_bundle)
    res_b = DatasetSplitter(split_cfg).split(dup_bundle)

    assert res_a.leakage_check_passed is True
    # Reproducible identical splits for identical seed
    for s in ("train", "val", "test"):
        assert res_a.splits[s].sample_ids == res_b.splits[s].sample_ids

    # Original and near-duplicate MUST land in the exact same split!
    orig_sid = dup_bundle.sample_ids[lg_idx]
    near_sid = dup_bundle.sample_ids[dup_pos]
    orig_split = next(s for s, b in res_a.splits.items() if orig_sid in b.sample_ids)
    near_split = next(s for s, b in res_a.splits.items() if near_sid in b.sample_ids)
    assert orig_split == near_split

    # 2. Scenario grouping on multi-window expanded dataset: windows sharing parent_sample_id never cross splits.
    expanded = bundle.slice_by_indices(
        [i for i in range(len(bundle.sample_ids)) for _ in range(2)]
    )
    expanded.manifest_df["parent_sample_id"] = expanded.manifest_df["scenario_id"].astype(str)
    expanded.sample_ids = [
        f"{sid}#w{idx % 2}" for idx, sid in enumerate(expanded.sample_ids)
    ]
    expanded.manifest_df["sample_id"] = expanded.sample_ids

    scen_split = DatasetSplitter(
        DatasetSplitConfig(group_by="scenario", random_seed=42)
    ).split(expanded)
    assert scen_split.leakage_check_passed is True
    tr_parents = set(scen_split.splits["train"].manifest_df["parent_sample_id"])
    va_parents = set(scen_split.splits["val"].manifest_df["parent_sample_id"])
    te_parents = set(scen_split.splits["test"].manifest_df["parent_sample_id"])
    assert tr_parents.isdisjoint(va_parents)
    assert tr_parents.isdisjoint(te_parents)
    assert va_parents.isdisjoint(te_parents)


@pytest.mark.unit
def test_balancer_balances_train_only_and_protects_test_set(
    simulated_imbalanced_bundle: ManagedDatasetBundle,
) -> None:
    """Balancer rejects test split balancing and balances train cleanly across all 6 classes."""
    split_res = DatasetSplitter(DatasetSplitConfig(random_seed=42)).split(
        simulated_imbalanced_bundle
    )

    # Explicitly calling balance_split on 'test' must fail with DomainValidationError.
    balancer = DatasetBalancer(BalancingConfig(strategy="oversample", random_seed=42))
    with pytest.raises(DomainValidationError, match="Test set protection violated"):
        balancer.balance_split(split_res.splits["test"], split_name="test")

    for strategy in ("oversample", "undersample", "hybrid_target"):
        cfg = BalancingConfig(
            strategy=strategy,
            target_count_per_class=4 if strategy == "hybrid_target" else None,
            random_seed=42,
        )
        balanced_splits, reports = DatasetBalancer(cfg).balance_splits(split_res.splits)

        # Test set MUST remain completely untouched.
        assert reports["test"].balanced is False
        assert reports["test"].counts_after == reports["test"].counts_before
        assert balanced_splits["test"].sample_ids == split_res.splits["test"].sample_ids

        # Train split must be equalized across all present classes.
        train_counts = list(balanced_splits["train"].class_distribution().values())
        assert len(set(train_counts)) == 1
        assert reports["train"].balanced is True

        # Balanced HEALTHY samples still preserve NaN fault distance and None manifest fields.
        tr_bundle = balanced_splits["train"]
        healthy_mask = tr_bundle.y_class == 0
        assert np.all(np.isnan(tr_bundle.y_distance_km[healthy_mask]))
        if "fault_location_km" in tr_bundle.manifest_df.columns:
            assert tr_bundle.manifest_df.loc[healthy_mask, "fault_location_km"].isna().all()


@pytest.mark.integration
def test_versioned_exporter_and_comprehensive_dataset_report(
    test_settings: AppSettings,
    simulated_imbalanced_bundle: ManagedDatasetBundle,
    db_session: Session,
    seeded_cable_profile,
    tmp_path: Path,
) -> None:
    """Export versioned .npy + CSV/Parquet splits, dataset report, and SQLite records."""
    split_cfg = DatasetSplitConfig(group_by="parameter_cluster", random_seed=42)
    split_res = DatasetSplitter(split_cfg).split(simulated_imbalanced_bundle)

    bal_cfg = BalancingConfig(strategy="oversample", random_seed=42)
    balanced_splits, bal_reports = DatasetBalancer(bal_cfg).balance_splits(split_res.splits)

    # Also attach synthetic processed array copies to test dual raw + processed .npy export.
    for b in balanced_splits.values():
        b.X_processed = b.X_raw.copy() if b.X_raw is not None else None

    export_cfg = DatasetExportConfig(
        dataset_name="xlpe_11kv_release",
        dataset_version="v1.0.0",
        metadata_format="both",
    )
    exporter = DatasetExporter(test_settings)
    artifacts = exporter.export(
        balanced_splits,
        config=export_cfg,
        split_result=split_res,
        balancing_reports=bal_reports,
        generation_config={
            "split_config": split_cfg.model_dump(mode="json"),
            "balancing_config": bal_cfg.model_dump(mode="json"),
        },
        output_root=tmp_path / "releases",
        db_session=db_session,
    )

    assert artifacts.registered_in_sqlite is True
    assert DatasetRecordRepository(db_session).count() == 3
    assert Path(artifacts.version_manifest_json).exists()
    assert Path(artifacts.generation_config_yaml).exists()
    assert Path(artifacts.dataset_report_json).exists()
    assert artifacts.split_manifest_csv and Path(artifacts.split_manifest_csv).exists()
    assert artifacts.split_manifest_parquet and Path(artifacts.split_manifest_parquet).exists()

    for split_name in ("train", "val", "test"):
        sp_files = artifacts.split_paths[split_name]
        assert sp_files["waveforms_raw_npy"] and Path(sp_files["waveforms_raw_npy"]).exists()
        assert sp_files["waveforms_processed_npy"] and Path(sp_files["waveforms_processed_npy"]).exists()
        assert sp_files["labels_class_npy"] and Path(sp_files["labels_class_npy"]).exists()
        assert sp_files["labels_distance_km_npy"] and Path(sp_files["labels_distance_km_npy"]).exists()
        assert sp_files["metadata_csv"] and Path(sp_files["metadata_csv"]).exists()
        assert sp_files["metadata_parquet"] and Path(sp_files["metadata_parquet"]).exists()

        # Reload exported split folder via DatasetLoader
        reloaded = DatasetLoader().load_raw(Path(sp_files["waveforms_raw_npy"]).parent)
        assert len(reloaded.sample_ids) == len(balanced_splits[split_name].sample_ids)
        assert reloaded.X_processed is not None

    # Inspect dataset_report.json contents
    report_data = json.loads(Path(artifacts.dataset_report_json).read_text(encoding="utf-8"))
    assert report_data["dataset_version"] == "v1.0.0"
    assert report_data["leakage_check_passed"] is True
    assert report_data["parameter_coverage"]["healthy_null_distance_verified"] is True
    assert report_data["parameter_coverage"]["healthy_null_resistance_verified"] is True
    assert set(report_data["all_six_classes_distribution"].keys()) == {
        op.value for op in OPERATING_CLASS_ORDER
    }
    assert "fault_location_km" in report_data["parameter_coverage"]["numeric_parameters"]
