"""Tests for Phase 5 waveform preprocessing, dataset validation, statistics, and leakage prevention."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy.orm import Session

from src.core.config import AppSettings
from src.core.exceptions import DomainValidationError
from src.dataset import (
    OPERATING_CLASS_ORDER,
    BatchScenarioConfig,
    DatasetValidationConfig,
    DatasetValidator,
    LoadedWaveformDataset,
    ScenarioBatchGenerator,
    from_simulation_results,
    load_generated_dataset,
)
from src.db.repositories import DatasetRecordRepository
from src.preprocessing import (
    DigitalFilter,
    FaultEventSegmenter,
    FilterConfig,
    NormalizationConfig,
    PreprocessingPipeline,
    PreprocessingPipelineConfig,
    SegmentationConfig,
    WaveletDenoiser,
    WaveletDenoisingConfig,
    WaveformNormalizer,
    apply_gaussian_snr_noise,
    evaluate_denoising_effect,
)
from src.simulation import OperatingClass, SimulationService


@pytest.fixture(scope="module")
def real_18_sample_dataset(tmp_path_factory: pytest.TempPathFactory) -> LoadedWaveformDataset:
    """Simulate 18 real 6-channel waveforms (3 per operating class) for Phase 5 tests."""
    from src.core.config import DEFAULT_CONFIG_PATH, load_settings

    tmp_dir = tmp_path_factory.mktemp("phase5_real_sim")
    settings = load_settings(
        config_path=DEFAULT_CONFIG_PATH,
        env_file=tmp_dir / ".env.missing",
        project_root=tmp_dir,
    )
    gen = ScenarioBatchGenerator(settings)
    cfg = BatchScenarioConfig.from_app_settings(
        settings,
        batch_name="phase5_18_real",
        total_samples=18,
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
    assert report.succeeded == 18
    return from_simulation_results(pairs, dataset_name="real_18_cable_dataset")


@pytest.mark.integration
def test_dataset_validator_quarantines_corrupted_and_invalid_samples(
    real_18_sample_dataset: LoadedWaveformDataset,
    tmp_path: Path,
) -> None:
    """Validator detects NaN, Inf, zero/flatline signals, wrong fs, and bad labels."""
    base = real_18_sample_dataset.slice_by_indices(list(range(6)))
    # Inject 5 corrupted rows cloned from valid base rows
    corrupt_rows = []
    corrupt_sids = []
    corrupt_ops = []
    corrupt_cls = []
    corrupt_dist = []
    corrupt_manifest_rows = []

    for tag, src_idx in (
        ("corrupt_nan", 0),
        ("corrupt_inf", 1),
        ("corrupt_zero", 2),
        ("corrupt_flatline", 3),
        ("corrupt_bad_fs", 4),
    ):
        wf = base.X_raw[src_idx].copy()
        row = base.manifest_df.iloc[src_idx].to_dict()
        row["scenario_id"] = tag
        if tag == "corrupt_nan":
            wf[100, 0] = np.nan
        elif tag == "corrupt_inf":
            wf[250, 4] = np.inf
        elif tag == "corrupt_zero":
            wf[:] = 0.0
        elif tag == "corrupt_flatline":
            wf[:, 2] = 123.0
        elif tag == "corrupt_bad_fs":
            row["sampling_rate_hz"] = 20000.0
        corrupt_rows.append(wf)
        corrupt_sids.append(tag)
        corrupt_ops.append(base.operating_classes[src_idx])
        corrupt_cls.append(int(base.y_class[src_idx]))
        corrupt_dist.append(float(base.y_distance_km[src_idx]))
        corrupt_manifest_rows.append(row)

    import pandas as pd

    mixed_ds = LoadedWaveformDataset(
        dataset_name="mixed_validation_test",
        sample_ids=[*base.sample_ids, *corrupt_sids],
        X_raw=np.concatenate([base.X_raw, np.stack(corrupt_rows, axis=0)], axis=0),
        y_class=np.concatenate([base.y_class, np.asarray(corrupt_cls, dtype=np.int64)]),
        y_distance_km=np.concatenate([base.y_distance_km, np.asarray(corrupt_dist, dtype=np.float64)]),
        operating_classes=[*base.operating_classes, *corrupt_ops],
        sampling_rate_hz=50000.0,
        channel_names=base.channel_names,
        manifest_df=pd.concat([base.manifest_df, pd.DataFrame(corrupt_manifest_rows)], ignore_index=True),
        cable_length_km=base.cable_length_km,
    )

    report_path = tmp_path / "validation_report.json"
    validator = DatasetValidator(DatasetValidationConfig(expected_sampling_rate_hz=50000.0))
    clean_ds, report = validator.validate_dataset(mixed_ds, report_output_path=report_path)

    assert report.total_samples == 11
    assert report.valid_count == 6
    assert report.rejected_count == 5
    assert len(clean_ds.sample_ids) == 6
    assert report_path.exists()

    rejected_by_id = {r.sample_id: r.reasons for r in report.rejected_samples}
    assert any("non-finite" in msg for msg in rejected_by_id["corrupt_nan"])
    assert any("non-finite" in msg for msg in rejected_by_id["corrupt_inf"])
    assert any("all-zero" in msg for msg in rejected_by_id["corrupt_zero"])
    assert any("flatline" in msg for msg in rejected_by_id["corrupt_flatline"])
    assert any("sampling_rate_hz" in msg for msg in rejected_by_id["corrupt_bad_fs"])


@pytest.mark.unit
def test_digital_filtering_on_real_simulation_waveforms(
    real_18_sample_dataset: LoadedWaveformDataset,
) -> None:
    """Verify lowpass, bandpass, highpass, and notch filtering preserve shape and raw input."""
    raw = real_18_sample_dataset.X_raw[:4].copy()
    raw_snapshot = raw.copy()

    for cfg in (
        FilterConfig(enabled=True, filter_type="lowpass", cutoff_hz=15000.0, order=4),
        FilterConfig(enabled=True, filter_type="bandpass", low_cutoff_hz=20.0, high_cutoff_hz=15000.0),
        FilterConfig(enabled=True, filter_type="highpass", cutoff_hz=200.0, order=2),
        FilterConfig(enabled=True, filter_type="notch", notch_freq_hz=5000.0),
        FilterConfig(enabled=False, filter_type="none"),
    ):
        filtered = DigitalFilter(cfg).apply(raw, sampling_rate_hz=50000.0)
        assert filtered.shape == raw.shape
        assert np.all(np.isfinite(filtered))
        assert np.array_equal(raw, raw_snapshot)

    # Lowpass at 15 kHz preserves 50 Hz fundamental energy cleanly.
    lp = DigitalFilter(FilterConfig(filter_type="lowpass", cutoff_hz=15000.0)).apply(
        raw, sampling_rate_hz=50000.0
    )
    assert float(np.sqrt(np.mean(lp[:, :, 0] ** 2))) > 0.9 * float(np.sqrt(np.mean(raw[:, :, 0] ** 2)))

    # Cutoff >= Nyquist must raise DomainValidationError.
    with pytest.raises(DomainValidationError, match="Nyquist"):
        DigitalFilter(FilterConfig(filter_type="lowpass", cutoff_hz=25000.0)).apply(
            raw, sampling_rate_hz=50000.0
        )


@pytest.mark.unit
def test_fault_event_segmentation_modes_on_real_waveforms(
    real_18_sample_dataset: LoadedWaveformDataset,
) -> None:
    """Verify auto_onset, inception_aligned, and sliding_window segmentation."""
    ds = real_18_sample_dataset
    seg_auto = FaultEventSegmenter(
        SegmentationConfig(mode="auto_onset", window_size_samples=1024, pre_event_samples=256)
    ).segment_batch(ds.X_raw, sampling_rate_hz=ds.sampling_rate_hz, manifest_df=ds.manifest_df)
    assert seg_auto.X_segments.shape == (len(ds.sample_ids), 1024, 6)

    # For faulted samples, detected onset sits near actual_inception_time_sec * 50000.
    for i, op in enumerate(ds.operating_classes):
        if op != OperatingClass.HEALTHY.value:
            actual_t = ds.manifest_df["actual_inception_time_sec"].iloc[i]
            expected_sample = int(round(float(actual_t) * ds.sampling_rate_hz))
            assert abs(int(seg_auto.detected_event_samples[i]) - expected_sample) <= 250

    seg_inc = FaultEventSegmenter(
        SegmentationConfig(mode="inception_aligned", window_size_samples=1024, pre_event_samples=256)
    ).segment_batch(ds.X_raw, sampling_rate_hz=ds.sampling_rate_hz, manifest_df=ds.manifest_df)
    assert seg_inc.X_segments.shape == (len(ds.sample_ids), 1024, 6)

    seg_slide = FaultEventSegmenter(
        SegmentationConfig(mode="sliding_window", window_size_samples=1024, stride_samples=2048)
    ).segment_batch(ds.X_raw[:3], sampling_rate_hz=ds.sampling_rate_hz)
    assert seg_slide.X_segments.shape[1:] == (1024, 6)
    assert len(seg_slide.source_indices) == seg_slide.X_segments.shape[0]


@pytest.mark.unit
def test_wavelet_denoising_optional_and_evaluated_against_raw(
    real_18_sample_dataset: LoadedWaveformDataset,
) -> None:
    """Verify disabled-by-default pass-through, exact reconstruction, and denoising evaluation."""
    clean = real_18_sample_dataset.X_raw[:3, :2048, :].copy()

    # Disabled by default returns exact copy
    passthru = WaveletDenoiser(WaveletDenoisingConfig(enabled=False)).apply(clean)
    assert np.array_equal(clean, passthru)

    # Zero threshold scale recovers original signal to near-machine precision
    for w_name in ("haar", "db2", "db4", "sym4"):
        exact_rec = WaveletDenoiser(
            WaveletDenoisingConfig(enabled=True, wavelet=w_name, level=3, threshold_scale=1e-15)
        ).apply(clean)
        assert np.max(np.abs(clean - exact_rec)) < 1e-6

    # Add 22 dB Gaussian noise and evaluate denoising effect vs noisy & clean references
    rng = np.random.default_rng(123)
    noisy, _snrs = apply_gaussian_snr_noise(clean, snr_db_range=(22.0, 22.1), rng=rng)
    denoised = WaveletDenoiser(
        WaveletDenoisingConfig(enabled=True, wavelet="db4", level=3, threshold_mode="soft")
    ).apply(noisy)
    assert denoised.shape == clean.shape
    eval_metrics = evaluate_denoising_effect(noisy, denoised)
    assert set(eval_metrics.keys()) == set(real_18_sample_dataset.channel_names)
    # Denoised signal gets closer to clean ground truth than the noisy signal on current channels
    noisy_err = float(np.sqrt(np.mean((noisy[:, :, 3:] - clean[:, :, 3:]) ** 2)))
    den_err = float(np.sqrt(np.mean((denoised[:, :, 3:] - clean[:, :, 3:]) ** 2)))
    assert den_err < noisy_err


@pytest.mark.unit
def test_normalization_prevents_val_test_leakage_and_inverts_cleanly(
    real_18_sample_dataset: LoadedWaveformDataset,
    tmp_path: Path,
) -> None:
    """Normalizer rejects fitting on val/test splits and supports z_score, min_max, robust, none."""
    x_train = real_18_sample_dataset.X_raw[:12, :1024, :].copy()
    x_val = real_18_sample_dataset.X_raw[12:15, :1024, :].copy()

    for bad_split in ("val", "validation", "test", "TEST"):
        with pytest.raises(DomainValidationError, match="Data leakage prevented"):
            WaveformNormalizer().fit(x_val, split_name=bad_split)

    for method in ("z_score", "min_max", "robust", "none"):
        norm = WaveformNormalizer(NormalizationConfig(method=method, scope="per_channel"))
        x_tr_norm = norm.fit_transform(x_train, split_name="train")
        x_val_norm = norm.transform(x_val)
        assert x_tr_norm.shape == x_train.shape
        assert x_val_norm.shape == x_val.shape

        if method == "z_score":
            assert np.allclose(np.mean(x_tr_norm, axis=(0, 1)), 0.0, atol=1e-6)
            assert np.allclose(np.std(x_tr_norm, axis=(0, 1)), 1.0, atol=1e-6)

        recovered = norm.inverse_transform(x_tr_norm)
        assert np.allclose(recovered, x_train, rtol=1e-6, atol=1e-6)

        saved_path = norm.save(tmp_path / f"norm_{method}.json")
        reloaded = WaveformNormalizer.load(saved_path)
        assert np.allclose(reloaded.transform(x_val), x_val_norm)


@pytest.mark.integration
def test_end_to_end_preprocessing_pipeline_preserves_raw_and_prevents_leakage(
    test_settings: AppSettings,
    real_18_sample_dataset: LoadedWaveformDataset,
    db_session: Session,
    seeded_cable_profile,
    tmp_path: Path,
) -> None:
    """Full pipeline separates raw vs processed, avoids leakage, saves reports & SQLite records."""
    cfg = PreprocessingPipelineConfig.from_app_settings(
        test_settings,
        enable_denoising=True,
        enable_noise_augmentation=True,
    )
    pipeline = PreprocessingPipeline(cfg, settings=test_settings)
    out_dir = tmp_path / "processed_bundle"

    result = pipeline.run(
        real_18_sample_dataset,
        output_dir=out_dir,
        db_session=db_session,
    )

    assert result.validation_report.valid_count == 18
    assert result.validation_report.rejected_count == 0
    assert result.normalizer.params is not None
    assert result.normalizer.params.fit_split == "train"
    assert result.normalizer.params.num_fit_samples == len(result.splits["train"].sample_ids)

    # Disjoint sample IDs across train/val/test
    tr_ids = set(result.splits["train"].sample_ids)
    va_ids = set(result.splits["val"].sample_ids)
    te_ids = set(result.splits["test"].sample_ids)
    assert tr_ids.isdisjoint(va_ids)
    assert tr_ids.isdisjoint(te_ids)
    assert va_ids.isdisjoint(te_ids)
    assert len(tr_ids) + len(va_ids) + len(te_ids) == 18

    # Raw dataset preserved separately and untouched, and reloadable via load_generated_dataset
    raw_npz = Path(result.saved_paths["raw_dataset_npz"])
    assert raw_npz.exists()
    with np.load(raw_npz) as raw_arc:
        assert raw_arc["X_raw"].shape == (18, 10000, 6)
        assert np.allclose(raw_arc["X_raw"], real_18_sample_dataset.X_raw.astype(np.float32))

    # Also test load_generated_dataset on Phase 4 dataset.npz format
    phase4_npz = tmp_path / "phase4_dataset.npz"
    np.savez_compressed(
        phase4_npz,
        X=real_18_sample_dataset.X_raw.astype(np.float32),
        y_class=real_18_sample_dataset.y_class,
        y_distance_km=real_18_sample_dataset.y_distance_km.astype(np.float32),
        scenario_ids=np.asarray(real_18_sample_dataset.sample_ids),
        channel_names=np.asarray(real_18_sample_dataset.channel_names),
    )
    reloaded_ds = load_generated_dataset(
        phase4_npz,
        manifest_csv_path=Path(result.saved_paths["raw_manifest_csv"]),
        dataset_name="reloaded_18",
    )
    assert len(reloaded_ds.sample_ids) == 18
    assert reloaded_ds.X_raw.shape == (18, 10000, 6)

    # Processed splits saved separately with raw segment counterparts
    for split_name in ("train", "val", "test"):
        sp_path = Path(result.saved_paths["processed_splits"][split_name])
        assert sp_path.exists()
        with np.load(sp_path) as sp_arc:
            n_sp = len(result.splits[split_name].sample_ids)
            assert sp_arc["X"].shape == (n_sp, 1024, 6)
            assert sp_arc["X_raw_segment"].shape == (n_sp, 1024, 6)
            assert sp_arc["y_class"].shape == (n_sp,)
            assert sp_arc["y_distance_km"].shape == (n_sp,)

    # Validation, statistics, denoising, and split manifest files saved
    assert Path(result.saved_paths["validation_report_json"]).exists()
    assert Path(result.saved_paths["statistics_report_json"]).exists()
    assert Path(result.saved_paths["denoising_evaluation_json"]).exists()
    assert Path(result.saved_paths["split_manifest_csv"]).exists()

    stats_doc = json.loads(Path(result.saved_paths["statistics_report_json"]).read_text(encoding="utf-8"))
    assert stats_doc["class_distribution"]["total_samples"] == 18
    assert stats_doc["raw_vs_processed_comparison"] is not None
    assert len(stats_doc["per_class_channel_stats"]) == len(OPERATING_CLASS_ORDER)

    # SQLite DatasetRecord registered for TRAIN, VAL, TEST
    assert DatasetRecordRepository(db_session).count() == 3

    # Also verify sliding_window mode produces valid aligned statistics
    slide_cfg = PreprocessingPipelineConfig.from_app_settings(test_settings)
    slide_cfg.segmentation = SegmentationConfig(
        mode="sliding_window", window_size_samples=1024, stride_samples=4096
    )
    slide_res = PreprocessingPipeline(slide_cfg, settings=test_settings).run(
        real_18_sample_dataset,
        output_dir=tmp_path / "processed_sliding",
    )
    assert slide_res.statistics_report.num_samples > 18
    assert "#" in slide_res.splits["train"].sample_ids[0]
