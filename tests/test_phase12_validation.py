"""Phase 12 comprehensive system validation: failure handling, roundtrips, DB/file integrity, and live boot."""

from __future__ import annotations

import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest
import requests

from src.core.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_settings
from src.core.exceptions import ConfigurationError, SimulationUnavailableError
from src.dataset import DatasetLoader
from src.db.repositories import (
    CableProfileRepository,
    DatasetRecordRepository,
    FaultPredictionRepository,
    ModelArtifactRepository,
    SimulationRunRepository,
)
from src.db.session import create_session_factory, create_sqlite_engine
from src.models.deep_learning import load_approved_splits, load_model_checkpoint
from src.services import DatasetAppService, SimulationAppService
from src.simulation import OperatingClass, SimulationRequest

RELEASE_DIR = Path("data/processed/releases/reference_cable_60/v1.0.0")


@pytest.mark.integration
def test_failed_simulation_and_invalid_configuration_handling(
    api_client: TestClient,
    tmp_path: Path,
) -> None:
    """Verify failed simulation state persistence and invalid configuration/HTTP error handling."""
    # 1. Unavailable MATLAB adapter raises 503 SERVICE_UNAVAILABLE and persists FAILED row
    resp_matlab = api_client.post(
        "/api/v1/simulation/submit",
        json={
            "operating_class": "LG",
            "fault_phases": ["A"],
            "fault_location_km": 3.0,
            "fault_resistance_ohm": 5.0,
            "adapter": "matlab",
            "persist_to_db": True,
        },
    )
    assert resp_matlab.status_code == 503
    assert resp_matlab.json()["success"] is False

    # 2. Invalid API request parameters return structured 422 error envelopes
    bad_sim = api_client.post(
        "/api/v1/simulation/submit",
        json={"operating_class": "LG", "fault_location_km": -1.0},
    )
    assert bad_sim.status_code == 422
    assert bad_sim.json()["success"] is False

    bad_train = api_client.post(
        "/api/v1/training/start",
        json={"release_dir": str(RELEASE_DIR.resolve()), "epochs": 0},
    )
    assert bad_train.status_code == 422

    # 3. Invalid config.yaml ModelConfig mismatch fails validation cleanly
    import yaml

    with DEFAULT_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        raw_yaml = yaml.safe_load(handle)
    raw_yaml["model"]["cnn_channels"] = [32, 64]
    raw_yaml["model"]["cnn_kernel_sizes"] = [7, 5, 3]
    bad_cfg_path = tmp_path / "bad_model_cfg.yaml"
    with bad_cfg_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(raw_yaml, handle)

    with pytest.raises(ConfigurationError, match="Configuration validation failed"):
        load_settings(config_path=bad_cfg_path, env_file=tmp_path / ".env.missing", project_root=tmp_path)


@pytest.mark.integration
def test_dataset_export_import_checkpoint_loading_and_new_waveform_prediction_and_db_consistency(
    api_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify export->import parity, checkpoint reload, unseen waveform prediction, and SQLite/disk links."""
    app_settings = api_client.app.state.settings  # type: ignore[union-attr]
    monkeypatch.setattr(app_settings.model, "experiments_dir", str(tmp_path / "phase12_exp"))

    # 1. Dataset export (CSV + Parquet + .npy) and import roundtrip verification
    export_resp = api_client.post(
        "/api/v1/datasets/export",
        json={
            "raw_dataset_path": str((RELEASE_DIR / "splits" / "train").resolve()),
            "dataset_name": "phase12_roundtrip_ds",
            "dataset_version": "v1.0.0",
            "balancing_strategy": "none",
            "metadata_format": "both",
            "persist_to_db": True,
        },
    )
    assert export_resp.status_code == 200, export_resp.text
    export_dir = Path(export_resp.json()["export_dir"])
    assert (export_dir / "version_manifest.json").exists()

    reloaded_splits = load_approved_splits(export_dir)
    assert sum(len(b.sample_ids) for b in reloaded_splits.values()) == 36
    assert (export_dir / "splits" / "train" / "metadata.parquet").exists()
    assert (export_dir / "splits" / "train" / "metadata.csv").exists()

    # 2. Train short model and reload checkpoint via load_model_checkpoint
    tr_resp = api_client.post(
        "/api/v1/training/start",
        json={
            "release_dir": str(export_dir.resolve()),
            "experiment_name": "phase12_ckpt_exp",
            "epochs": 2,
            "batch_size": 12,
            "enable_tensorboard": False,
            "run_async": False,
        },
    )
    assert tr_resp.status_code == 202, tr_resp.text
    ckpt_path = tr_resp.json()["best_checkpoint_pt"]
    predictor = load_model_checkpoint(ckpt_path, device="cpu")
    assert predictor.standardizer is not None
    assert predictor.checkpoint_metadata is not None
    assert predictor.checkpoint_metadata.best_epoch >= 1

    # 3. Run two brand-new unseen simulations (HEALTHY & HIGH_R) and submit raw waveforms for prediction
    for op_cls, loc_km, res_ohm in [("HEALTHY", None, None), ("HIGH_R", 7.75, 350.0)]:
        sim_resp = api_client.post(
            "/api/v1/simulation/submit",
            json={
                "operating_class": op_cls,
                "fault_phases": ["A"] if op_cls == "HIGH_R" else None,
                "fault_location_km": loc_km,
                "fault_resistance_ohm": res_ohm,
                "inception_angle_deg": 123.0,
                "enforce_resistance_bounds": False,
                "persist_to_db": True,
                "run_async": False,
            },
        )
        assert sim_resp.status_code == 202, sim_resp.text
        sim_id = sim_resp.json()["simulation_id"]
        wfd = api_client.get(f"/api/v1/simulation/{sim_id}/results").json()["waveforms"]
        new_wf = np.column_stack([wfd["Va"], wfd["Vb"], wfd["Vc"], wfd["Ia"], wfd["Ib"], wfd["Ic"]])
        # Take a 1024-sample window mimicking unseen field transient acquisition
        window_wf = new_wf[:1024]

        pred_resp = api_client.post(
            "/api/v1/prediction/predict",
            json={
                "checkpoint_path": ckpt_path,
                "waveforms": window_wf.tolist(),
                "sample_id": f"new_unseen_{op_cls}_{sim_id}",
                "persist_to_db": True,
            },
        )
        assert pred_resp.status_code == 200, pred_resp.text
        pdata = pred_resp.json()
        assert sum(pdata["class_probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
        if pdata["predicted_class"] == "HEALTHY":
            assert pdata["predicted_distance_km"] is None
        else:
            assert pdata["predicted_distance_km"] is not None
            assert 0.0 <= pdata["predicted_distance_km"] <= 10.0

    # 4. Full File Storage <-> SQLite Database Consistency Audit
    sf = api_client.app.state.session_factory  # type: ignore[union-attr]
    with sf() as db_sess:
        cables = CableProfileRepository(db_sess).list_all()
        sims = SimulationRunRepository(db_sess).list_all()
        datasets = DatasetRecordRepository(db_sess).list_all()
        models = ModelArtifactRepository(db_sess).list_all()
        preds = FaultPredictionRepository(db_sess).list_recent(limit=50)

        assert len(cables) >= 1
        assert len(sims) == 2
        assert len(datasets) >= 3
        assert len(models) >= 1
        assert len(preds) == 2

        for sim_row in sims:
            arts = (sim_row.parameters_json or {}).get("artifacts") or {}
            assert Path(arts["waveforms_npz"]).exists()
            assert Path(arts["config_yaml"]).exists()
        for ds_row in datasets:
            assert Path(ds_row.file_path).exists()
        for m_row in models:
            assert Path(m_row.artifact_path).exists()
        for p_row in preds:
            assert p_row.model_artifact_id is not None
            assert p_row.cable_profile_id == cables[0].id


@pytest.mark.unit
def test_workspace_sqlite_database_consistency() -> None:
    """Verify persistent project SQLite database matches disk artifacts with zero broken links."""
    settings = load_settings(PROJECT_ROOT / "config.yaml", project_root=PROJECT_ROOT)
    db_file = PROJECT_ROOT / "database" / "cable_fault.db"
    if not db_file.exists():
        pytest.skip("Workspace database not initialized yet.")

    engine = create_sqlite_engine(settings.resolved_database_url())
    sf = create_session_factory(engine)
    try:
        with sf() as sess:
            for d in DatasetRecordRepository(sess).list_all():
                assert Path(d.file_path).exists(), f"Missing dataset file: {d.file_path}"
            for m in ModelArtifactRepository(sess).list_all():
                assert Path(m.artifact_path).exists(), f"Missing model checkpoint: {m.artifact_path}"
    finally:
        engine.dispose()


@pytest.mark.integration
def test_live_uvicorn_server_startup_and_health(tmp_path: Path) -> None:
    """Boot real FastAPI/uvicorn subprocess on an ephemeral localhost port and verify readiness."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    env = os.environ.copy()
    db_path = tmp_path / "live_boot.db"
    env["DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"
    env["LOG_DIR"] = str(tmp_path / "logs")

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "src.api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    base_url = f"http://127.0.0.1:{port}"
    ready_payload: dict[str, Any] | None = None
    try:
        deadline = time.time() + 45.0
        while time.time() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5)
                raise AssertionError(
                    f"uvicorn exited prematurely (rc={proc.returncode}): {err.decode(errors='ignore')}"
                )
            try:
                resp = requests.get(f"{base_url}/health/ready", timeout=2.0)
                if resp.status_code == 200:
                    ready_payload = resp.json()
                    break
            except requests.RequestException:
                pass
            time.sleep(0.5)

        assert ready_payload is not None, "Timed out waiting for live uvicorn /health/ready"
        assert ready_payload["status"] == "ready"
        assert ready_payload["database"]["connected"] is True

        info_resp = requests.get(f"{base_url}/api/v1/system/info", timeout=5.0)
        assert info_resp.status_code == 200
        assert info_resp.json()["modules"]["deep_learning"] == "ready"
        assert info_resp.json()["modules"]["scientific_evaluation"] == "ready"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
