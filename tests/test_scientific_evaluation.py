"""Phase 10 tests for model comparison, ablation variants, distance analysis, and visual reports."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest
import torch

from src.core.config import load_settings
from src.evaluation import (
    BASE_PAPER_AVG_ERROR_KM,
    ComparisonExperimentConfig,
    DistanceRangeConfig,
    ModelComparisonRunner,
    build_paper_comparison_report,
    compute_ablation_effects,
    evaluate_errors_by_distance_range,
)
from src.models.deep_learning import (
    CNNBiLSTMSEModel,
    MultiTaskModelConfig,
    load_approved_splits,
)

RELEASE_DIR = Path("data/processed/releases/reference_cable_60/v1.0.0")


@pytest.mark.unit
def test_deep_learning_ablation_variants_and_parameter_progression() -> None:
    """Verify CNN-only, BiLSTM-only, CNN+BiLSTM, CNN+BiLSTM+SE, and Full Multi-Task forward cleanly."""
    with pytest.raises(ValueError, match="use_cnn or use_bilstm"):
        MultiTaskModelConfig(use_cnn=False, use_bilstm=False)

    x = torch.randn(4, 64, 6)
    configs = {
        "cnn_only": MultiTaskModelConfig(
            use_cnn=True, use_bilstm=False, use_se_attention=False, use_auxiliary_heads=False
        ),
        "bilstm_only": MultiTaskModelConfig(
            use_cnn=False, use_bilstm=True, use_se_attention=False, use_auxiliary_heads=False
        ),
        "cnn_bilstm": MultiTaskModelConfig(
            use_cnn=True, use_bilstm=True, use_se_attention=False, use_auxiliary_heads=False
        ),
        "cnn_bilstm_se": MultiTaskModelConfig(
            use_cnn=True, use_bilstm=True, use_se_attention=True, use_auxiliary_heads=False
        ),
        "full_multitask": MultiTaskModelConfig(
            use_cnn=True, use_bilstm=True, use_se_attention=True, use_auxiliary_heads=True
        ),
    }
    param_counts: dict[str, int] = {}
    for name, cfg in configs.items():
        model = CNNBiLSTMSEModel(cfg)
        out = model(x)
        assert out.fault_class_logits.shape == (4, 6), name
        assert out.distance_km.shape == (4,), name
        assert out.high_r_logit.shape == (4,), name
        assert out.cable_health_logit.shape == (4,), name
        params = model.count_parameters()
        param_counts[name] = int(params["total_parameters"])
        loss = model.build_loss_fn()
        assert cfg.use_auxiliary_heads or (loss.high_r_weight == 0.0 and loss.health_weight == 0.0)

    assert param_counts["cnn_bilstm"] < param_counts["cnn_bilstm_se"]
    assert param_counts["cnn_bilstm_se"] < param_counts["full_multitask"]


@pytest.mark.unit
def test_distance_range_error_breakdown_handles_bins_and_healthy_exclusion() -> None:
    """Verify distance bin MAE/RMSE/max/R2 computation, endpoint inclusion, and empty bins."""
    y_cls = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    y_true = np.array([np.nan, 0.5, 1.5, 5.0, 8.5, 10.0], dtype=np.float64)
    y_pred = np.array([4.0, 0.7, 1.1, 4.5, 8.2, 9.4], dtype=np.float64)

    rows = evaluate_errors_by_distance_range(
        model_name="sample_model",
        y_true_distance_km=y_true,
        y_pred_distance_km=y_pred,
        y_class=y_cls,
        config=DistanceRangeConfig(cable_length_km=10.0, num_bins=5),
    )
    assert len(rows) == 5
    # Bin 0.0-2.0 contains errors |0.5-0.7|=0.2 and |1.5-1.1|=0.4 -> MAE = 0.3, max = 0.4
    assert rows[0].range_label == "0.0-2.0 km"
    assert rows[0].num_faulted_samples == 2
    assert rows[0].mae_km == pytest.approx(0.3, abs=1e-6)
    assert rows[0].max_error_km == pytest.approx(0.4, abs=1e-6)
    # Empty bin 2.0-4.0 km
    assert rows[1].num_faulted_samples == 0
    assert rows[1].mae_km is None
    # Boundary sample 10.0 km included in last bin 8.0-10.0 km
    assert rows[4].num_faulted_samples == 2
    assert rows[4].mae_km == pytest.approx(0.45, abs=1e-6)


@pytest.mark.unit
def test_paper_comparison_definition_audit_and_ablation_effects() -> None:
    """Verify 1.6 km definition audit prevents improper comparisons and calculates ablation deltas."""
    paper = build_paper_comparison_report(
        [
            {"model_name": "rf_baseline", "mae_km": 1.4},
            {"model_name": "1d_cnn", "mae_km": 2.1},
        ],
        cable_length_km=10.0,
        num_test_samples=12,
        num_faulted_test_samples=10,
        dataset_name="synthetic_ref",
        is_dataset_identical=False,
    )
    assert paper.audit.reference_error_km == BASE_PAPER_AVG_ERROR_KM
    assert paper.audit.error_definition_mathematically_equivalent is True
    assert paper.audit.is_dataset_identical is False
    assert paper.comparisons[0].delta_vs_1_6_km == pytest.approx(-0.2, abs=1e-6)
    assert paper.comparisons[0].lower_error_than_1_6_km_on_local_split is True
    assert paper.comparisons[0].comparability_status == "MATH_EQUIVALENT_DIFFERENT_DATA"
    assert paper.comparisons[1].delta_vs_1_6_km == pytest.approx(0.5, abs=1e-6)
    assert paper.comparisons[1].lower_error_than_1_6_km_on_local_split is False

    # Zero faulted samples -> NOT_COMPARABLE
    bad_paper = build_paper_comparison_report(
        [{"model_name": "only_healthy", "mae_km": None}],
        num_test_samples=4,
        num_faulted_test_samples=0,
    )
    assert bad_paper.audit.error_definition_mathematically_equivalent is False
    assert bad_paper.comparisons[0].comparability_status == "NOT_COMPARABLE"

    mock_metrics = {
        "bilstm_only": {
            "accuracy": 0.4, "macro_f1": 0.35, "mae_km": 2.5, "rmse_km": 2.9,
            "high_r_f1": 0.2, "cable_health_f1": 0.5, "total_parameters": 50000, "single_sample_latency_ms": 2.0,
        },
        "1d_cnn": {
            "accuracy": 0.5, "macro_f1": 0.45, "mae_km": 2.2, "rmse_km": 2.6,
            "high_r_f1": 0.3, "cable_health_f1": 0.6, "total_parameters": 20000, "single_sample_latency_ms": 0.5,
        },
        "cnn_bilstm": {
            "accuracy": 0.6, "macro_f1": 0.55, "mae_km": 1.9, "rmse_km": 2.3,
            "high_r_f1": 0.4, "cable_health_f1": 0.7, "total_parameters": 70000, "single_sample_latency_ms": 2.4,
        },
        "cnn_bilstm_se": {
            "accuracy": 0.65, "macro_f1": 0.61, "mae_km": 1.75, "rmse_km": 2.1,
            "high_r_f1": 0.45, "cable_health_f1": 0.75, "total_parameters": 80000, "single_sample_latency_ms": 2.6,
        },
        "full_cnn_bilstm_se_multitask": {
            "accuracy": 0.7, "macro_f1": 0.68, "mae_km": 1.5, "rmse_km": 1.85,
            "high_r_f1": 0.6, "cable_health_f1": 0.85, "total_parameters": 95000, "single_sample_latency_ms": 2.8,
        },
    }
    ab = compute_ablation_effects(mock_metrics)
    assert len(ab) == 4
    assert [r.component_tested for r in ab] == [
        "CNN Branch",
        "Bi-LSTM Branch",
        "Squeeze-and-Excitation Attention",
        "Auxiliary Multi-Task Heads",
    ]
    assert ab[2].delta_macro_f1 == pytest.approx(0.06, abs=1e-6)
    assert ab[2].delta_localization_mae_km == pytest.approx(-0.15, abs=1e-6)
    assert ab[3].delta_high_r_f1 == pytest.approx(0.15, abs=1e-6)


@pytest.mark.integration
def test_full_comparison_runner_on_shared_release_and_visual_reports(tmp_path: Path) -> None:
    """Run complete Phase 10 comparison on Phase 6 release and validate CSV, JSON, PNG, MD, HTML."""
    splits = load_approved_splits(RELEASE_DIR)
    settings = load_settings()

    base_dl_cfg = MultiTaskModelConfig(
        cnn_channels=(16, 32),
        cnn_kernel_sizes=(5, 3),
        cnn_pool_size=2,
        bilstm_hidden_dim=16,
        bilstm_num_layers=1,
        bilstm_downsample_stride=8,
        se_reduction_ratio=4,
        fusion_dim=32,
        head_hidden_dim=16,
        dropout_rate=0.1,
    )
    comp_cfg = ComparisonExperimentConfig(
        comparison_name="phase10_shared_release_test",
        dataset_name="reference_cable_60",
        dataset_version="v1.0.0",
        dl_epochs=3,
        dl_batch_size=12,
        dl_early_stopping_patience=3,
        dl_enable_tensorboard=False,
        dl_base_model_config=base_dl_cfg,
        rf_n_estimators=20,
        svm_c=5.0,
        random_seed=42,
    )

    runner = ModelComparisonRunner(settings)
    report = runner.run(splits, config=comp_cfg, output_root=tmp_path / "comparisons")

    expected_models = [
        "rf_baseline",
        "svm_baseline",
        "rf_svm_ensemble_baseline",
        "1d_cnn",
        "bilstm_only",
        "cnn_bilstm",
        "cnn_bilstm_se",
        "full_cnn_bilstm_se_multitask",
    ]
    assert [s.model_name for s in report.model_summaries] == expected_models
    assert report.test_sample_ids == splits["test"].sample_ids
    assert len(report.ablation_effects) == 4
    assert len(report.efficiency_benchmarks) == 8
    assert report.paper_comparison.audit.error_definition_mathematically_equivalent is True
    assert report.paper_comparison.audit.is_dataset_identical is False

    # Verify all generated CSV, JSON, PNG, Markdown, and HTML files exist cleanly.
    for key in (
        "summary_csv",
        "high_r_csv",
        "cable_health_csv",
        "distance_range_errors_csv",
        "ablation_deltas_csv",
        "efficiency_csv",
        "paper_comparison_csv",
        "test_predictions_all_models_csv",
        "confusion_matrices_grid_png",
        "prediction_vs_actual_distance_png",
        "distance_range_errors_png",
        "model_comparison_overview_png",
        "ablation_contributions_png",
        "scientific_comparison_report_json",
        "scientific_comparison_report_md",
        "scientific_comparison_report_html",
    ):
        p = Path(report.saved_paths[key])
        assert p.exists() and p.stat().st_size > 100, f"Invalid artifact for {key}: {p}"

    summary_df = pd.read_csv(report.saved_paths["summary_csv"])
    assert len(summary_df) == 8
    pred_df = pd.read_csv(report.saved_paths["test_predictions_all_models_csv"])
    assert pred_df["sample_id"].tolist() == splits["test"].sample_ids

    with Path(report.saved_paths["scientific_comparison_report_json"]).open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
        assert loaded["split_signature_sha256"] == report.split_signature_sha256


@pytest.mark.integration
def test_api_evaluation_compare_and_system_info_endpoints(
    api_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify POST /api/v1/evaluation/compare and system readiness status."""
    info_resp = api_client.get("/api/v1/system/info")
    assert info_resp.status_code == 200
    assert info_resp.json()["modules"]["scientific_evaluation"] == "ready"

    app_settings = api_client.app.state.settings  # type: ignore[union-attr]
    monkeypatch.setattr(app_settings.model, "experiments_dir", str(tmp_path / "api_eval"))

    resp = api_client.post(
        "/api/v1/evaluation/compare",
        json={
            "release_dir": str(RELEASE_DIR.resolve()),
            "comparison_name": "api_comp_smoke",
            "dl_epochs": 2,
            "dl_batch_size": 12,
            "rf_n_estimators": 15,
            "svm_c": 5.0,
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert len(data["model_summaries"]) == 8
    assert Path(data["saved_paths"]["scientific_comparison_report_html"]).exists()
