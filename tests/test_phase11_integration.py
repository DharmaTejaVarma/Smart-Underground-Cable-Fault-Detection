"""Phase 11 end-to-end integration tests for FastAPI services, job queue, SQLite, and 9 Streamlit pages."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest
import requests

from src.core.config import AppSettings
from src.models.deep_learning import load_approved_splits
from src.ui import app as ui_app
from src.ui.views import PAGE_NAMES

RELEASE_DIR = Path("data/processed/releases/reference_cable_60/v1.0.0")


@pytest.mark.integration
def test_phase11_generation_async_report_and_cancel_endpoints(api_client: TestClient) -> None:
    """Verify async generation job creation, queue wait, progress, report, and safe cancel."""
    job_mgr = api_client.app.state.job_manager  # type: ignore[union-attr]

    create_resp = api_client.post(
        "/api/v1/generation/jobs",
        json={
            "prompt": "Generate 6 samples with LG, LL, LLG, LLL, High-R and Healthy classes.",
            "dataset_name": "phase11_async_ds",
            "chunk_size": 3,
            "run_async": True,
        },
    )
    assert create_resp.status_code == 202, create_resp.text
    job_id = create_resp.json()["job_id"]
    assert create_resp.json()["status"] == "QUEUED"

    job_mgr.wait(job_id, timeout=120.0)

    status_resp = api_client.get(f"/api/v1/generation/jobs/{job_id}")
    assert status_resp.status_code == 200
    assert status_resp.json()["status"] in ("COMPLETED", "COMPLETED_WITH_WARNINGS")
    assert status_resp.json()["accepted_count"] == 6

    report_resp = api_client.get(f"/api/v1/generation/jobs/{job_id}/report")
    assert report_resp.status_code == 200
    assert report_resp.json()["accepted_count"] == 6
    assert Path(report_resp.json()["saved_dataset_paths"]["dataset_npz_path"]).exists()

    # Safe cancellation on paused generation job
    pause_resp = api_client.post(
        "/api/v1/generation/jobs",
        json={
            "prompt": "Generate 6 samples with LG, LL, LLG, LLL, High-R and Healthy classes.",
            "dataset_name": "phase11_cancel_ds",
            "chunk_size": 2,
            "max_chunks_per_run": 1,
            "run_async": False,
        },
    )
    assert pause_resp.status_code == 202
    pause_id = pause_resp.json()["job_id"]
    assert pause_resp.json()["status"] == "PAUSED"

    cancel_resp = api_client.post(f"/api/v1/generation/jobs/{pause_id}/cancel")
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["status"] == "CANCELLED"
    cancel_rep = api_client.get(f"/api/v1/generation/jobs/{pause_id}/report")
    assert cancel_rep.status_code == 200
    assert cancel_rep.json()["status"] == "CANCELLED"


@pytest.mark.integration
def test_phase11_simulation_dataset_training_eval_prediction_workflow(
    api_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full end-to-end backend REST workflow from simulation -> dataset -> train -> eval -> predict."""
    app_settings: AppSettings = api_client.app.state.settings  # type: ignore[union-attr]
    job_mgr = api_client.app.state.job_manager  # type: ignore[union-attr]

    # 1. Simulation submit, status, and NPZ results retrieval
    sim_resp = api_client.post(
        "/api/v1/simulation/submit",
        json={
            "operating_class": "LG",
            "fault_phases": ["A"],
            "fault_location_km": 4.2,
            "fault_resistance_ohm": 10.0,
            "inception_angle_deg": 45.0,
            "persist_to_db": True,
            "run_async": False,
        },
    )
    assert sim_resp.status_code == 202, sim_resp.text
    sim_id = sim_resp.json()["simulation_id"]
    assert Path(sim_resp.json()["waveforms_npz_path"]).exists()

    sim_status = api_client.get(f"/api/v1/simulation/{sim_id}/status")
    assert sim_status.status_code == 200
    assert sim_status.json()["status"] == "COMPLETED"

    sim_results = api_client.get(f"/api/v1/simulation/{sim_id}/results")
    assert sim_results.status_code == 200
    wfs = sim_results.json()["waveforms"]
    assert set(("time_s", "Va", "Vb", "Vc", "Ia", "Ib", "Ic")).issubset(wfs.keys())

    sim_list = api_client.get("/api/v1/simulation/runs")
    assert sim_list.status_code == 200
    assert any(r["simulation_id"] == sim_id for r in sim_list.json())

    # 1b. Async simulation submit -> wait -> SQLite status -> NPZ results
    sim_async_resp = api_client.post(
        "/api/v1/simulation/submit",
        json={
            "operating_class": "HIGH_R",
            "fault_phases": ["A"],
            "fault_location_km": 6.5,
            "fault_resistance_ohm": 250.0,
            "enforce_resistance_bounds": False,
            "persist_to_db": True,
            "run_async": True,
        },
    )
    assert sim_async_resp.status_code == 202, sim_async_resp.text
    async_sim_id = sim_async_resp.json()["simulation_id"]
    job_mgr.wait(sim_async_resp.json()["job_id"], timeout=60.0)
    assert api_client.get(f"/api/v1/simulation/{async_sim_id}/status").json()["status"] == "COMPLETED"
    assert api_client.get(f"/api/v1/simulation/{async_sim_id}/results").status_code == 200

    # 2. Dataset list, info, statistics, validate, and export using shared release path
    monkeypatch.setattr(app_settings.model, "experiments_dir", str(tmp_path / "exp_results"))
    abs_release = str(RELEASE_DIR.resolve())

    export_resp = api_client.post(
        "/api/v1/datasets/export",
        json={
            "raw_dataset_path": str((RELEASE_DIR / "splits" / "train").resolve()),
            "dataset_name": "phase11_exported",
            "dataset_version": "v1.0.0",
            "balancing_strategy": "none",
            "metadata_format": "csv",
            "persist_to_db": True,
        },
    )
    assert export_resp.status_code == 200, export_resp.text

    ds_list = api_client.get("/api/v1/datasets")
    assert ds_list.status_code == 200
    assert len(ds_list.json()["versioned_releases"]) >= 1
    rel_ident = ds_list.json()["versioned_releases"][0]["identifier"]

    ds_info = api_client.get(f"/api/v1/datasets/{rel_ident}")
    assert ds_info.status_code == 200
    assert ds_info.json()["kind"] == "versioned_release"

    ds_stats = api_client.get(f"/api/v1/datasets/{rel_ident}/statistics")
    assert ds_stats.status_code == 200
    assert (
        "all_six_classes_distribution" in ds_stats.json()
        or "overall_class_distribution" in ds_stats.json()
        or "class_distribution" in ds_stats.json()
    )

    ds_val = api_client.post(f"/api/v1/datasets/{rel_ident}/validate")
    assert ds_val.status_code == 200
    assert ds_val.json()["kind"] == "release_validation"

    # 3. Async model training -> status -> history -> checkpoints
    train_resp = api_client.post(
        "/api/v1/training/start",
        json={
            "release_dir": abs_release,
            "experiment_name": "phase11_dl_exp",
            "epochs": 2,
            "batch_size": 12,
            "enable_tensorboard": False,
            "run_async": True,
        },
    )
    assert train_resp.status_code == 202, train_resp.text
    train_job_id = train_resp.json()["job_id"]
    job_mgr.wait(train_job_id, timeout=180.0)

    train_st = api_client.get(f"/api/v1/training/jobs/{train_job_id}")
    assert train_st.status_code == 200
    assert train_st.json()["status"] == "COMPLETED"
    ckpt_pt = train_st.json()["best_checkpoint_pt"]
    assert Path(ckpt_pt).exists()

    train_hist = api_client.get(f"/api/v1/training/jobs/{train_job_id}/history")
    assert train_hist.status_code == 200
    assert len(train_hist.json()["history"]) == 2

    ckpts_resp = api_client.get("/api/v1/training/checkpoints")
    assert ckpts_resp.status_code == 200
    assert any(c["checkpoint_path"] == ckpt_pt for c in ckpts_resp.json()["pytorch_checkpoint_files"])

    # Cancel on already-completed training job must raise 409 CONFLICT (never fabricate cancel success)
    bad_cancel = api_client.post(f"/api/v1/training/jobs/{train_job_id}/cancel")
    assert bad_cancel.status_code == 409

    # 4. Evaluation metrics, comparison report, confusion matrices, and PNG figure serving
    metrics_resp = api_client.get("/api/v1/evaluation/metrics/phase11_dl_exp")
    assert metrics_resp.status_code == 200
    assert metrics_resp.json()["kind"] == "deep_learning"

    cm_resp = api_client.get("/api/v1/evaluation/confusion-matrices/phase11_dl_exp")
    assert cm_resp.status_code == 200
    assert len(cm_resp.json()["confusion_matrices"]["test"]) == 6

    cmp_resp = api_client.post(
        "/api/v1/evaluation/compare",
        json={
            "release_dir": abs_release,
            "comparison_name": "phase11_cmp",
            "dl_epochs": 1,
            "dl_batch_size": 12,
            "rf_n_estimators": 10,
        },
    )
    assert cmp_resp.status_code == 200, cmp_resp.text

    rep_get = api_client.get("/api/v1/evaluation/reports/phase11_cmp")
    assert rep_get.status_code == 200
    assert len(rep_get.json()["model_summaries"]) == 8
    assert rep_get.json()["markdown_report"] is not None

    fig_get = api_client.get("/api/v1/evaluation/figures/phase11_cmp/model_comparison_overview.png")
    assert fig_get.status_code == 200
    assert fig_get.headers["content-type"] == "image/png"

    # 5. Prediction endpoint + SQLite FaultPredictionLog verification + 422 validation
    test_wf = load_approved_splits(RELEASE_DIR)["test"].X_raw[0].tolist()
    pred_resp = api_client.post(
        "/api/v1/prediction/predict",
        json={
            "checkpoint_path": ckpt_pt,
            "waveforms": test_wf,
            "sample_id": "phase11_test_000",
            "persist_to_db": True,
        },
    )
    assert pred_resp.status_code == 200, pred_resp.text
    pdata = pred_resp.json()
    assert pdata["predicted_class"] in {"HEALTHY", "LG", "LL", "LLG", "LLL", "HIGH_R"}
    assert pdata["high_r_status"] in {"HIGH_R_DETECTED", "NON_HIGH_R"}
    assert pdata["cable_health_status"] in {"HEALTHY", "FAULTED"}
    assert pdata["logged_prediction_id"] is not None

    hist_resp = api_client.get("/api/v1/prediction/history")
    assert hist_resp.status_code == 200
    assert any(h["id"] == pdata["logged_prediction_id"] for h in hist_resp.json())

    bad_pred = api_client.post(
        "/api/v1/prediction/predict",
        json={"checkpoint_path": ckpt_pt, "waveforms": [[1.0, 2.0]], "sample_id": "bad"},
    )
    assert bad_pred.status_code == 422


def _bridge_requests_to_testclient(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bridge outgoing requests calls from Streamlit directly into FastAPI TestClient."""
    from urllib.parse import urlencode, urlparse

    class _ResponseBridge:
        def __init__(self, inner: Any) -> None:
            self.status_code = inner.status_code
            self.ok = 200 <= inner.status_code < 400
            self.reason = inner.reason_phrase
            self.text = inner.text
            self.content = inner.content
            self._inner = inner

        def json(self) -> Any:
            return self._inner.json()

    def _to_path(url: str, params: dict[str, Any] | None = None) -> str:
        parsed = urlparse(url)
        q = f"?{urlencode(params)}" if params else ""
        return f"{parsed.path}{q}"

    monkeypatch.setattr(
        requests,
        "get",
        lambda url, params=None, **_kw: _ResponseBridge(api_client.get(_to_path(url, params))),
    )
    monkeypatch.setattr(
        requests,
        "post",
        lambda url, json=None, **_kw: _ResponseBridge(api_client.post(_to_path(url), json=json)),
    )


@pytest.mark.integration
def test_streamlit_all_four_pages_connected_to_live_fastapi_backend(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drive all 4 retained Streamlit pages cleanly against the in-process FastAPI backend."""
    from streamlit.testing.v1 import AppTest

    _bridge_requests_to_testclient(api_client, monkeypatch)

    at = AppTest.from_file(str(ui_app.PROJECT_ROOT / "src" / "ui" / "app.py"), default_timeout=25)
    at.run()
    assert not at.exception
    nav_opts = list(at.sidebar.radio[0].options)
    assert nav_opts == [
        "Dashboard",
        "Fault Detection & Localization",
        "Diagnosis History",
        "Reports",
    ]
    for removed in (
        "Dataset Validation",
        "Model Training",
        "Model Evaluation",
        "AI Dataset Generation",
        "Simulation Configuration",
        "Dataset Explorer",
    ):
        assert removed not in nav_opts

    for page_name in PAGE_NAMES:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Streamlit exception on page '{page_name}': {at.exception}"


@pytest.mark.integration
def test_streamlit_fault_detection_history_and_reports_roundtrip(
    api_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify end-to-end flow: Fault Detection & Localization -> Diagnosis History -> Reports."""
    from streamlit.testing.v1 import AppTest

    app_settings: AppSettings = api_client.app.state.settings  # type: ignore[union-attr]
    monkeypatch.setattr(app_settings.model, "experiments_dir", str(tmp_path / "ui_flow_exp"))
    monkeypatch.setattr(app_settings.dataset, "processed_dir", str((ui_app.PROJECT_ROOT / "data" / "processed").resolve()))
    _bridge_requests_to_testclient(api_client, monkeypatch)

    # First ensure one fast trained checkpoint exists via backend API.
    train_resp = api_client.post(
        "/api/v1/training/start",
        json={
            "release_dir": str(RELEASE_DIR.resolve()),
            "experiment_name": "ui_flow_ckpt",
            "epochs": 1,
            "batch_size": 12,
            "enable_tensorboard": False,
            "run_async": False,
        },
    )
    assert train_resp.status_code == 202, train_resp.text

    at = AppTest.from_file(str(ui_app.PROJECT_ROOT / "src" / "ui" / "app.py"), default_timeout=25)
    at.run()

    # Verify only the four required user modules exist in navigation.
    nav_opts = list(at.sidebar.radio[0].options)
    assert nav_opts == PAGE_NAMES
    assert len(nav_opts) == 4

    # Switch to "Fault Detection & Localization", trigger prediction using a held-out test sample.
    at.sidebar.radio[0].set_value("Fault Detection & Localization").run()
    assert not at.exception
    pred_btns = [b for b in at.button if "Run Fault Prediction" in (b.label or "")]
    assert len(pred_btns) == 1
    pred_btns[0].click().run()
    assert not at.exception

    pred_history = api_client.get("/api/v1/prediction/history").json()
    assert len(pred_history) >= 1
    assert pred_history[0]["predicted_fault_type"] in {"HEALTHY", "LG", "LL", "LLG", "LLL", "HIGH_R"}

    # Verify Diagnosis History displays the saved prediction record.
    at.sidebar.radio[0].set_value("Diagnosis History").run()
    assert not at.exception
    assert any(df_el.value is not None and len(df_el.value) >= 1 for df_el in at.dataframe)

    # Verify Reports consumes real diagnosis history cleanly.
    at.sidebar.radio[0].set_value("Reports").run()
    assert not at.exception
    assert any(df_el.value is not None and len(df_el.value) >= 1 for df_el in at.dataframe)
