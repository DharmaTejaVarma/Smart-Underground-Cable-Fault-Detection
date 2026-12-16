"""Tests for Phase 7 traditional ML baseline models, feature extraction, and benchmark runner."""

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
    BatchScenarioConfig,
    DatasetExportConfig,
    DatasetExporter,
    DatasetLoader,
    DatasetSplitConfig,
    DatasetSplitter,
    ManagedDatasetBundle,
    ScenarioBatchGenerator,
    from_simulation_results,
)
from src.db.repositories import ModelArtifactRepository
from src.models.baseline import (
    BASE_PAPER_DISCLAIMER,
    BaselineBenchmarkRunner,
    BaselineExperimentConfig,
    FeatureExtractionConfig,
    RandomForestClassifierConfig,
    RandomForestDistanceRegressor,
    RandomForestFaultClassifier,
    RandomForestRegressorConfig,
    SVMFaultClassifier,
    SVMFaultClassifierConfig,
    WaveformFeatureExtractor,
)
from src.preprocessing import FaultEventSegmenter, SegmentationConfig
from src.simulation import OperatingClass, SimulationService


@pytest.fixture(scope="module")
def shared_36_sample_splits(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[dict[str, ManagedDatasetBundle], Path]:
    """Generate 36 real 6-class waveforms, segment, split by scenario/cluster, and export release."""
    tmp_dir = tmp_path_factory.mktemp("phase7_shared_splits")
    settings = load_settings(
        config_path=DEFAULT_CONFIG_PATH,
        env_file=tmp_dir / ".env.missing",
        project_root=tmp_dir,
    )
    gen = ScenarioBatchGenerator(settings)
    cfg = BatchScenarioConfig.from_app_settings(
        settings,
        batch_name="phase7_benchmark_36",
        total_samples=36,
        random_seed=42,
        class_distribution_mode="balanced",
    )
    batch = gen.generate(cfg)
    pairs, report = gen.execute_simulations(
        batch,
        simulation_service=SimulationService(settings),
        adapter="python",
        save_sim_configs=False,
    )
    assert report.succeeded == 36
    loaded = from_simulation_results(pairs, dataset_name="phase7_benchmark_36")

    # Segment 1024-sample fault event windows just like Phase 5/8 pipeline.
    seg_out = FaultEventSegmenter(
        SegmentationConfig(mode="auto_onset", window_size_samples=1024, pre_event_samples=256)
    ).segment_batch(loaded.X_raw, sampling_rate_hz=loaded.sampling_rate_hz, manifest_df=loaded.manifest_df)
    loaded.X_raw = seg_out.X_segments

    bundle = DatasetLoader.from_loaded_waveform_dataset(loaded, dataset_version="v1.0.0")
    split_res = DatasetSplitter(
        DatasetSplitConfig(group_by="parameter_cluster", random_seed=42)
    ).split(bundle)

    exporter = DatasetExporter(settings)
    artifacts = exporter.export(
        split_res.splits,
        config=DatasetExportConfig(
            dataset_name="phase7_benchmark_36",
            dataset_version="v1.0.0",
            metadata_format="both",
            export_raw_waveforms=True,
            export_processed_waveforms=False,
        ),
        split_result=split_res,
        output_root=tmp_dir / "releases",
    )
    return split_res.splits, Path(artifacts.export_dir)


@pytest.mark.unit
def test_feature_extractor_statistical_frequency_and_three_phase(
    shared_36_sample_splits: tuple[dict[str, ManagedDatasetBundle], Path],
    tmp_path: Path,
) -> None:
    """Extract statistical, frequency-domain, and three-phase features and persist config."""
    splits, _ = shared_36_sample_splits
    train_bundle = splits["train"]
    assert train_bundle.X_raw is not None

    extractor = WaveformFeatureExtractor(FeatureExtractionConfig(sampling_rate_hz=50000.0))
    feats = extractor.extract_batch(train_bundle.X_raw)
    assert feats.shape == (len(train_bundle.sample_ids), len(extractor.feature_names))
    assert feats.shape[1] == 151  # 6*13 stat + 6*9 freq + 19 three-phase
    assert np.all(np.isfinite(feats))

    # Zero-sequence I0 RMS feature is near 0 for HEALTHY and positive for LG fault.
    i0_col = extractor.feature_names.index("three_phase_I0_rms")
    healthy_idx = train_bundle.operating_classes.index(OperatingClass.HEALTHY.value)
    lg_idx = train_bundle.operating_classes.index(OperatingClass.LG.value)
    assert feats[healthy_idx, i0_col] < 0.5
    assert feats[lg_idx, i0_col] > 10.0

    # Save and reload feature extraction config
    cfg_path = tmp_path / "feat_cfg.json"
    extractor.save_config(cfg_path)
    reloaded = WaveformFeatureExtractor.load_config(cfg_path)
    assert reloaded.feature_names == extractor.feature_names
    assert np.allclose(reloaded.extract_batch(train_bundle.X_raw[:2]), feats[:2])


@pytest.mark.unit
def test_individual_baseline_models_fit_predict_healthy_mask_and_roundtrip(
    shared_36_sample_splits: tuple[dict[str, ManagedDatasetBundle], Path],
    tmp_path: Path,
) -> None:
    """Verify RF classifier, SVM classifier, and RF distance regressor standalone + save/load."""
    splits, _ = shared_36_sample_splits
    tr, te = splits["train"], splits["test"]
    assert tr.X_raw is not None and te.X_raw is not None

    # 1. RandomForestFaultClassifier
    rf_clf = RandomForestFaultClassifier(RandomForestClassifierConfig(n_estimators=50, random_state=42))
    rf_clf.fit(tr.X_raw, tr.y_class)
    rf_pred, rf_rep = rf_clf.evaluate(te.X_raw, te.y_class, split_name="test")
    assert rf_rep.accuracy >= 0.5
    assert len(rf_rep.confusion_matrix) == 6
    assert len(rf_rep.confusion_matrix[0]) == 6
    probs = rf_clf.predict_proba(te.X_raw)
    assert np.allclose(np.sum(probs, axis=1), 1.0)

    rf_dir = tmp_path / "rf_clf"
    rf_clf.save(rf_dir)
    rf_loaded = RandomForestFaultClassifier.load(rf_dir)
    assert np.array_equal(rf_loaded.predict(te.X_raw), rf_pred)

    # 2. SVMFaultClassifier
    svm_clf = SVMFaultClassifier(SVMFaultClassifierConfig(c=10.0, random_state=42))
    svm_clf.fit(tr.X_raw, tr.y_class)
    svm_pred, svm_rep = svm_clf.evaluate(te.X_raw, te.y_class, split_name="test")
    assert 0.0 <= svm_rep.accuracy <= 1.0
    svm_dir = tmp_path / "svm_clf"
    svm_clf.save(svm_dir)
    svm_loaded = SVMFaultClassifier.load(svm_dir)
    assert np.array_equal(svm_loaded.predict(te.X_raw), svm_pred)

    # 3. RandomForestDistanceRegressor: excludes Healthy samples & masks Healthy outputs as NaN
    rf_reg = RandomForestDistanceRegressor(RandomForestRegressorConfig(n_estimators=50, random_state=42))
    # Attempting to train solely on Healthy samples must fail cleanly.
    healthy_only_mask = tr.y_class == 0
    with pytest.raises(DomainValidationError, match="zero faulted samples"):
        rf_reg.fit(tr.X_raw[healthy_only_mask], tr.y_distance_km[healthy_only_mask], y_class=tr.y_class[healthy_only_mask])

    rf_reg.fit(tr.X_raw, tr.y_distance_km, y_class=tr.y_class)
    reg_preds, reg_rep = rf_reg.evaluate(te.X_raw, te.y_distance_km, y_class=te.y_class, split_name="test")
    assert reg_rep.num_healthy_excluded == int(np.sum(te.y_class == 0))
    assert reg_rep.mae_km >= 0.0
    # Predictions for Healthy samples MUST be NaN (null), and faulted predictions MUST be finite in [0, 10].
    te_healthy = te.y_class == 0
    assert np.all(np.isnan(reg_preds[te_healthy]))
    assert np.all(np.isfinite(reg_preds[~te_healthy]))

    reg_dir = tmp_path / "rf_reg"
    rf_reg.save(reg_dir)
    reg_loaded = RandomForestDistanceRegressor.load(reg_dir)
    assert np.allclose(
        reg_loaded.predict(te.X_raw, predicted_classes=te.y_class),
        reg_preds,
        equal_nan=True,
    )


@pytest.mark.integration
def test_baseline_benchmark_runner_uses_shared_split_and_saves_to_experiments_results(
    test_settings: AppSettings,
    shared_36_sample_splits: tuple[dict[str, ManagedDatasetBundle], Path],
    db_session: Session,
    tmp_path: Path,
) -> None:
    """Run all 3 baselines on the shared Phase 6 release split and inspect experiments/results/."""
    _, release_dir = shared_36_sample_splits
    runner = BaselineBenchmarkRunner(test_settings)
    loaded_splits = runner.load_splits_from_release(release_dir)

    exp_out_root = tmp_path / "experiments" / "results"
    cfg = BaselineExperimentConfig(
        experiment_name="shared_split_baseline_v1",
        dataset_name="phase7_benchmark_36",
        dataset_version="v1.0.0",
        feature_config=FeatureExtractionConfig(sampling_rate_hz=50000.0),
        rf_classifier=RandomForestClassifierConfig(n_estimators=100, random_state=42),
        svm_classifier=SVMFaultClassifierConfig(c=10.0, random_state=42),
        rf_regressor=RandomForestRegressorConfig(n_estimators=100, random_state=42),
    )

    report = runner.run(
        loaded_splits,
        config=cfg,
        output_root=exp_out_root,
        db_session=db_session,
    )

    assert report.disclaimer == BASE_PAPER_DISCLAIMER
    assert report.registered_in_sqlite is True
    assert ModelArtifactRepository(db_session).count() == 3

    # Verify all required artifacts saved under experiments/results/<experiment_name>/
    report_json = Path(report.saved_paths["baseline_evaluation_report_json"])
    assert report_json.exists()
    assert Path(report.saved_paths["feature_extraction_config_json"]).exists()
    assert Path(report.saved_paths["split_reference_json"]).exists()
    assert Path(report.saved_paths["classification_comparison_csv"]).exists()
    assert Path(report.saved_paths["confusion_matrix_rf_test_csv"]).exists()
    assert Path(report.saved_paths["confusion_matrix_svm_test_csv"]).exists()
    assert Path(report.saved_paths["regression_predictions_test_csv"]).exists()

    for model_key in ("random_forest_classifier", "svm_classifier", "rf_distance_regressor"):
        m_dir = Path(report.saved_paths["models"][model_key])
        assert (m_dir / "model.joblib").exists()
        assert (m_dir / "feature_config.json").exists()
        assert (m_dir / "model_config.json").exists()

    # Verify Healthy rows in regression_predictions_test.csv preserve null distance predictions.
    pred_df = pd.read_csv(report.saved_paths["regression_predictions_test_csv"])
    healthy_rows = pred_df[pred_df["true_class"] == "HEALTHY"]
    assert len(healthy_rows) >= 1
    assert healthy_rows["true_distance_km"].isna().all()
    assert healthy_rows["rf_pred_distance_km_oracle_masked"].isna().all()

    saved_doc = json.loads(report_json.read_text(encoding="utf-8"))
    assert saved_doc["split_signature_sha256"] == report.split_signature_sha256
