"""Phase 9 unit and integration tests for multi-task training, Optuna tuning, evaluation, and prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest
import torch

from src.core.config import load_settings
from src.core.exceptions import DomainValidationError
from src.dataset.loader import ManagedDatasetBundle
from src.db.repositories import ModelArtifactRepository
from src.db.session import create_session_factory, create_sqlite_engine, init_db
from src.models.deep_learning import (
    CNNBiLSTMSEModel,
    CableFaultPredictor,
    CableFaultWaveformDataset,
    ChannelStandardizer,
    LossEpochTracker,
    MultiTaskCableFaultLoss,
    MultiTaskLossConfig,
    MultiTaskModelConfig,
    MultiTaskTrainer,
    OptunaHyperparameterTuner,
    OptunaTuningConfig,
    MultiTaskTrainingConfig,
    build_split_dataloaders,
    derive_multitask_targets,
    evaluate_multitask_model,
    load_approved_splits,
    load_model_checkpoint,
)

RELEASE_DIR = Path("data/processed/releases/reference_cable_60/v1.0.0")


def _make_synthetic_bundle(
    name: str,
    *,
    num_per_class: int = 4,
    seq_len: int = 128,
    seed: int = 0,
    scale_multiplier: float = 1.0,
) -> ManagedDatasetBundle:
    """Create a small deterministic 6-class waveform bundle for fast unit tests."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 0.02, seq_len, dtype=np.float32)
    waveforms: list[np.ndarray] = []
    y_class: list[int] = []
    y_dist: list[float] = []
    op_names: list[str] = []
    sample_ids: list[str] = []
    rows: list[dict[str, Any]] = []
    class_names = ["HEALTHY", "LG", "LL", "LLG", "LLL", "HIGH_R"]

    idx = 0
    for cls_idx, cls_name in enumerate(class_names):
        for k in range(num_per_class):
            dist = float("nan") if cls_idx == 0 else float(1.0 + 2.0 * k + 0.3 * cls_idx)
            # Class-dependent harmonic/amplitude signatures so training loss reliably decreases.
            amp_v = (1.0 + 0.25 * cls_idx) * scale_multiplier
            amp_i = (0.5 + 0.6 * cls_idx + (0.05 * dist if not np.isnan(dist) else 0.0)) * scale_multiplier
            sig = np.zeros((seq_len, 6), dtype=np.float32)
            for p in range(3):
                phase = 2.0 * np.pi * 50.0 * t - p * (2.0 * np.pi / 3.0)
                fault_boost = 1.8 if (cls_idx in (1, 5) and p == 0) else (1.5 if cls_idx >= 2 and p <= 1 else 1.0)
                sig[:, p] = amp_v * np.sin(phase) / fault_boost + 0.02 * rng.standard_normal(seq_len)
                sig[:, 3 + p] = amp_i * fault_boost * np.sin(phase - 0.3) + 0.02 * rng.standard_normal(seq_len)
            sid = f"{name}_{cls_name}_{idx:03d}"
            waveforms.append(sig)
            y_class.append(cls_idx)
            y_dist.append(dist)
            op_names.append(cls_name)
            sample_ids.append(sid)
            rows.append(
                {
                    "sample_id": sid,
                    "operating_class": cls_name,
                    "class_index": cls_idx,
                    "fault_location_km": None if np.isnan(dist) else dist,
                    "sampling_rate_hz": 50000.0,
                    "cable_length_km": 10.0,
                }
            )
            idx += 1

    return ManagedDatasetBundle(
        dataset_name=name,
        sample_ids=sample_ids,
        y_class=np.asarray(y_class, dtype=np.int64),
        y_distance_km=np.asarray(y_dist, dtype=np.float64),
        operating_classes=op_names,
        sampling_rate_hz=50000.0,
        channel_names=("Va", "Vb", "Vc", "Ia", "Ib", "Ic"),
        manifest_df=pd.DataFrame(rows),
        X_raw=np.stack(waveforms, axis=0),
        X_processed=None,
        cable_length_km=10.0,
    )


@pytest.mark.unit
def test_losses_and_epoch_tracker_with_configurable_weights() -> None:
    """Verify MultiTaskLossConfig variants and LossEpochTracker sample-weighted aggregation."""
    loss_cfg = MultiTaskLossConfig(
        classification_weight=1.5,
        localization_weight=0.8,
        high_r_weight=0.4,
        health_weight=0.6,
        distance_loss_type="l1",
        label_smoothing=0.05,
    )
    loss_fn = MultiTaskCableFaultLoss(config=loss_cfg)
    model = CNNBiLSTMSEModel(
        MultiTaskModelConfig(cnn_channels=(16, 32), cnn_kernel_sizes=(5, 3), bilstm_hidden_dim=16)
    )
    x = torch.randn(4, 32, 6)
    y_cls = torch.tensor([0, 1, 5, 2], dtype=torch.long)
    y_dist = torch.tensor([float("nan"), 2.0, 6.5, 4.0], dtype=torch.float32)

    out = model(x)
    targets = derive_multitask_targets(y_cls, y_dist)
    batch_loss = loss_fn(out, targets)

    tracker = LossEpochTracker()
    tracker.update(batch_loss, batch_size=4)
    epoch_summary = tracker.compute()
    assert epoch_summary["num_samples"] == 4
    assert epoch_summary["num_fault_samples"] == 3
    assert epoch_summary["num_healthy_samples"] == 1
    assert epoch_summary["total_loss"] == pytest.approx(float(batch_loss.total_loss.item()), abs=1e-5)


@pytest.mark.unit
def test_dataset_dataloader_and_train_only_standardization_prevents_leakage() -> None:
    """Standardizer must fit strictly on train data; overlapping splits must be rejected."""
    train_b = _make_synthetic_bundle("tr", num_per_class=2, seed=1, scale_multiplier=1.0)
    val_b = _make_synthetic_bundle("va", num_per_class=1, seed=2, scale_multiplier=100.0)
    test_b = _make_synthetic_bundle("te", num_per_class=1, seed=3, scale_multiplier=500.0)

    loaders, standardizer, source = build_split_dataloaders(
        {"train": train_b, "val": val_b, "test": test_b},
        batch_size=4,
        standardize_inputs=True,
        include_test=True,
    )
    assert source == "raw"
    assert standardizer is not None
    expected_mean = np.mean(train_b.X_raw, axis=(0, 1))
    assert np.allclose(standardizer.mean, expected_mean.tolist(), atol=1e-4)

    batch_x, batch_cls, batch_dist = next(iter(loaders["train"]))
    assert batch_x.shape == (4, 128, 6)
    assert batch_cls.dtype == torch.int64
    assert batch_dist.dtype == torch.float32

    # Overlapping sample IDs between splits must raise DomainValidationError.
    val_leaky = _make_synthetic_bundle("tr", num_per_class=1, seed=9)
    with pytest.raises(DomainValidationError, match="Data leakage detected"):
        build_split_dataloaders({"train": train_b, "val": val_leaky}, batch_size=4)


@pytest.mark.unit
def test_optuna_tuning_keeps_test_split_untouched_and_unreported(tmp_path: Path) -> None:
    """Verify Optuna tunes strictly on train+val without accessing or reporting test data."""
    train_b = _make_synthetic_bundle("tr", num_per_class=2, seq_len=64, seed=11)
    val_b = _make_synthetic_bundle("va", num_per_class=1, seq_len=64, seed=12)

    settings = load_settings()
    base_cfg = MultiTaskTrainingConfig(
        experiment_name="optuna_isolation_check",
        epochs=4,
        batch_size=6,
        enable_tensorboard=False,
        model_config_override=MultiTaskModelConfig(
            cnn_channels=(16, 32),
            cnn_kernel_sizes=(5, 3),
            bilstm_hidden_dim=16,
            bilstm_num_layers=1,
            fusion_dim=32,
            head_hidden_dim=16,
            sequence_length=64,
        ),
    )
    tuning_cfg = OptunaTuningConfig(
        n_trials=2,
        epochs_per_trial=2,
        early_stopping_patience=2,
        objective_metric="val_total_loss",
        study_name="isolated_study",
        seed=7,
    )

    tuner = OptunaHyperparameterTuner(settings)
    tuning_result, updated_cfg = tuner.tune(
        train_bundle=train_b,
        val_bundle=val_b,
        base_training_config=base_cfg,
        tuning_config=tuning_cfg,
        output_dir=tmp_path / "tuning",
    )

    assert tuning_result.n_trials_completed == 2
    assert tuning_result.test_evaluated_during_tuning is False
    assert "test" not in tuning_result.model_dump_json().lower().replace("test_evaluated_during_tuning", "").replace("test split was untouched", "")
    for t in tuning_result.trials:
        assert "test_accuracy" not in t
        assert "test_loss" not in t
    assert (tmp_path / "tuning" / "optuna_study.json").exists()
    assert (tmp_path / "tuning" / "optuna_trials.csv").exists()
    assert updated_cfg.optuna_tuning is None


@pytest.mark.integration
def test_end_to_end_training_early_stopping_tensorboard_eval_and_predict_on_shared_release(
    tmp_path: Path,
) -> None:
    """Train CNN–BiLSTM–SE end-to-end on Phase 6 shared release and verify all artifacts."""
    assert RELEASE_DIR.exists(), f"Expected shared Phase 6 release at {RELEASE_DIR}"
    splits = load_approved_splits(RELEASE_DIR)
    assert len(splits["train"].sample_ids) == 36
    assert len(splits["val"].sample_ids) == 12
    assert len(splits["test"].sample_ids) == 12

    settings = load_settings()
    model_cfg = MultiTaskModelConfig(
        cnn_channels=(16, 32),
        cnn_kernel_sizes=(5, 3),
        cnn_pool_size=2,
        bilstm_hidden_dim=24,
        bilstm_num_layers=1,
        bilstm_downsample_stride=4,
        se_reduction_ratio=4,
        fusion_dim=48,
        head_hidden_dim=24,
        dropout_rate=0.1,
    )
    train_cfg = MultiTaskTrainingConfig(
        experiment_name="test_dl_shared_release",
        dataset_name="reference_cable_60",
        dataset_version="v1.0.0",
        epochs=6,
        batch_size=12,
        learning_rate=2e-3,
        early_stopping_patience=4,
        lr_scheduler_type="reduce_on_plateau",
        lr_scheduler_patience=2,
        enable_tensorboard=True,
        evaluate_test_after_training=True,
        random_seed=42,
        model_config_override=model_cfg,
        optuna_tuning=OptunaTuningConfig(
            n_trials=2,
            epochs_per_trial=2,
            early_stopping_patience=2,
            tune_architecture=False,
        ),
    )

    db_path = tmp_path / "dl_phase9.db"
    engine = create_sqlite_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(engine)
    session_factory = create_session_factory(engine)

    trainer = MultiTaskTrainer(settings)
    with session_factory() as session:
        report = trainer.run(
            splits,
            config=train_cfg,
            output_root=tmp_path / "results",
            db_session=session,
        )
        session.commit()
        repo = ModelArtifactRepository(session)
        registered = repo.get_by_name_version("cnn_bilstm_se_multitask", "test_dl_shared_release_v1.0.0")
        assert registered is not None
        assert registered.framework == "pytorch"

    engine.dispose()

    assert report.registered_in_sqlite is True
    assert report.epochs_completed <= 6
    assert 1 <= report.best_epoch <= report.epochs_completed
    assert report.optuna_tuning is not None
    assert report.optuna_tuning.test_evaluated_during_tuning is False

    # Verify per-task losses tracked in every epoch history record.
    assert len(report.history) == report.epochs_completed
    for rec in report.history:
        assert rec.train_total_loss >= 0.0
        assert rec.train_fault_class_loss >= 0.0
        assert rec.train_distance_loss >= 0.0
        assert rec.train_high_r_loss >= 0.0
        assert rec.train_cable_health_loss >= 0.0

    # Verify TensorBoard event file written.
    tb_files = list((tmp_path / "results" / "test_dl_shared_release" / "tensorboard").glob("events.out.tfevents.*"))
    assert len(tb_files) >= 1

    # Verify required evaluation metrics (Classification, Localization excluding Healthy, High-R, Health).
    assert report.test_evaluation is not None
    test_eval = report.test_evaluation
    assert len(test_eval.classification.confusion_matrix) == 6
    assert test_eval.classification.accuracy >= 0.0
    assert test_eval.classification.macro_precision >= 0.0
    assert test_eval.classification.macro_recall >= 0.0
    assert test_eval.classification.macro_f1 >= 0.0

    loc = test_eval.localization_oracle_masked
    assert loc.num_healthy_excluded == 2
    assert loc.num_faulted_samples == 10
    assert loc.mae_km >= 0.0
    assert loc.rmse_km >= 0.0
    assert loc.max_error_km >= 0.0
    assert loc.r2_score is not None

    assert test_eval.high_r_detection.precision >= 0.0
    assert test_eval.high_r_detection.recall >= 0.0
    assert test_eval.high_r_detection.f1_score >= 0.0
    assert test_eval.cable_health_classification.precision >= 0.0
    assert test_eval.cable_health_classification.recall >= 0.0
    assert test_eval.cable_health_classification.f1_score >= 0.0

    # Verify checkpoint roundtrip & predict_bundle / predict_single consistency.
    ckpt_path = Path(report.saved_paths["best_checkpoint_pt"])
    assert ckpt_path.exists()
    predictor = CableFaultPredictor.from_checkpoint(ckpt_path, device="cpu")
    reloaded_preds = predictor.predict_bundle(splits["test"])
    assert reloaded_preds.sample_ids == splits["test"].sample_ids

    saved_pred_df = pd.read_csv(report.saved_paths["test_predictions_csv"])
    assert len(saved_pred_df) == 12
    assert np.array_equal(
        reloaded_preds.predicted_class_index,
        saved_pred_df["predicted_class_index"].to_numpy(dtype=np.int64),
    )

    single_wf = splits["test"].X_raw[0]
    single_out = predictor.predict_single(single_wf, sample_id=splits["test"].sample_ids[0])
    assert single_out["predicted_class_index"] == int(reloaded_preds.predicted_class_index[0])
    assert (single_out["predicted_distance_km"] is None) == (single_out["predicted_class_index"] == 0)

    # Verify saved report & config JSONs exist.
    for key in (
        "training_config_json",
        "model_config_json",
        "loss_config_json",
        "split_reference_json",
        "normalization_stats_json",
        "epoch_metrics_csv",
        "val_evaluation_json",
        "test_evaluation_json",
        "confusion_matrix_test_csv",
        "training_report_json",
    ):
        assert Path(report.saved_paths[key]).exists(), f"Missing artifact: {key}"


@pytest.mark.unit
def test_early_stopping_and_lr_scheduler_step_cleanly(tmp_path: Path) -> None:
    """Verify EarlyStoppingMonitor triggers and Cosine/Step LR schedulers update learning rate."""
    train_b = _make_synthetic_bundle("tr", num_per_class=2, seq_len=64, seed=21)
    val_b = _make_synthetic_bundle("va", num_per_class=1, seq_len=64, seed=22)

    cfg = MultiTaskTrainingConfig(
        experiment_name="early_stop_sched_test",
        epochs=10,
        batch_size=6,
        learning_rate=1e-3,
        early_stopping_patience=1,
        early_stopping_min_delta=100.0,  # Forces no improvement after epoch 1 -> stops at epoch 2.
        lr_scheduler_type="cosine",
        enable_tensorboard=False,
        evaluate_test_after_training=False,
        model_config_override=MultiTaskModelConfig(
            cnn_channels=(16, 32),
            cnn_kernel_sizes=(5, 3),
            bilstm_hidden_dim=16,
            bilstm_num_layers=1,
            fusion_dim=32,
            head_hidden_dim=16,
            sequence_length=64,
        ),
    )
    trainer = MultiTaskTrainer()
    report = trainer.run(
        {"train": train_b, "val": val_b},
        config=cfg,
        output_root=tmp_path / "es_runs",
    )
    assert report.stopped_early is True
    assert report.epochs_completed == 2
    assert report.best_epoch == 1
    assert report.history[1].learning_rate < report.history[0].learning_rate


@pytest.mark.integration
def test_api_model_train_and_predict_endpoints(
    api_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify POST /api/v1/model/train and POST /api/v1/model/predict execute cleanly."""
    app_settings = api_client.app.state.settings  # type: ignore[union-attr]
    exp_override = tmp_path / "api_experiments"
    monkeypatch.setattr(app_settings.model, "experiments_dir", str(exp_override))

    train_payload = {
        "release_dir": str(RELEASE_DIR.resolve()),
        "experiment_name": "api_dl_smoke",
        "epochs": 2,
        "batch_size": 12,
        "learning_rate": 0.001,
        "early_stopping_patience": 2,
        "enable_tensorboard": False,
        "enable_optuna_tuning": False,
        "persist_to_db": True,
    }
    train_resp = api_client.post("/api/v1/model/train", json=train_payload)
    assert train_resp.status_code == 200, train_resp.text
    report_data = train_resp.json()
    assert report_data["experiment_name"] == "api_dl_smoke"
    assert report_data["registered_in_sqlite"] is True
    ckpt_path = report_data["saved_paths"]["best_checkpoint_pt"]
    assert Path(ckpt_path).exists()

    splits = load_approved_splits(RELEASE_DIR)
    sample_wf = splits["test"].X_raw[0].tolist()
    pred_resp = api_client.post(
        "/api/v1/model/predict",
        json={
            "checkpoint_path": ckpt_path,
            "waveforms": sample_wf,
            "sample_id": splits["test"].sample_ids[0],
        },
    )
    assert pred_resp.status_code == 200, pred_resp.text
    pred_data = pred_resp.json()
    assert pred_data["sample_id"] == splits["test"].sample_ids[0]
    assert pred_data["predicted_class"] in {"HEALTHY", "LG", "LL", "LLG", "LLL", "HIGH_R"}
    assert len(pred_data["class_probabilities"]) == 6
