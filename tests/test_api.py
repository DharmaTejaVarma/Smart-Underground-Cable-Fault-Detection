"""Integration tests for FastAPI startup, health checks, config endpoints, and cable CRUD."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.core.exceptions import DatabaseError


@pytest.mark.integration
def test_root_and_health_endpoints(api_client: TestClient) -> None:
    """Verify root discovery, liveness, readiness, and correlation headers."""
    root_resp = api_client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.json()["docs_url"] == "/docs"
    assert "X-Request-ID" in root_resp.headers
    assert "X-Process-Time-Ms" in root_resp.headers

    health_resp = api_client.get("/health", headers={"X-Request-ID": "custom-req-99"})
    assert health_resp.status_code == 200
    assert health_resp.headers["X-Request-ID"] == "custom-req-99"
    assert health_resp.json()["status"] == "ok"

    ready_resp = api_client.get("/health/ready")
    assert ready_resp.status_code == 200
    ready_data = ready_resp.json()
    assert ready_data["status"] == "ready"
    assert ready_data["database"]["connected"] is True
    assert ready_data["database"]["foreign_keys_enabled"] is True


@pytest.mark.integration
def test_system_info_and_config_endpoints(api_client: TestClient) -> None:
    """Verify system status summary and active YAML configuration snapshot."""
    info_resp = api_client.get("/api/v1/system/info")
    assert info_resp.status_code == 200
    info = info_resp.json()
    assert info["modules"]["sqlite_database"] == "ready"
    assert info["modules"]["simulation"] == "ready"
    assert info["modules"]["scenario_generator"] == "ready"
    assert info["modules"]["ai_agent"] == "ready"
    assert info["modules"]["preprocessing"] == "ready"
    assert info["modules"]["data_validation"] == "ready"
    assert info["modules"]["dataset_management"] == "ready"
    assert info["modules"]["baseline_models"] == "ready"
    assert info["database_counts"]["cable_profiles"] == 1

    cfg_resp = api_client.get("/api/v1/system/config")
    assert cfg_resp.status_code == 200
    cfg = cfg_resp.json()
    assert cfg["cable"]["cable_type"] == "XLPE"
    assert cfg["model"]["framework"] == "pytorch"


@pytest.mark.integration
def test_cable_crud_lifecycle_and_error_envelopes(api_client: TestClient) -> None:
    """Verify full SQLite-backed CRUD lifecycle and structured error responses."""
    list_resp = api_client.get("/api/v1/cables")
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 1

    payload = {
        "name": "XLPE-33kV-Feeder-2",
        "cable_type": "XLPE",
        "rated_voltage_kv": 33.0,
        "length_km": 12.5,
        "conductor_material": "aluminum",
        "cross_section_mm2": 400.0,
        "resistance_ohm_per_km": 0.078,
        "inductance_mh_per_km": 0.33,
        "capacitance_uf_per_km": 0.25,
    }
    create_resp = api_client.post("/api/v1/cables", json=payload)
    assert create_resp.status_code == 201
    created = create_resp.json()
    cable_id = created["id"]
    assert created["name"] == "XLPE-33kV-Feeder-2"

    # Duplicate name -> 409 CONFLICT
    dup_resp = api_client.post("/api/v1/cables", json=payload)
    assert dup_resp.status_code == 409
    assert dup_resp.json()["success"] is False
    assert dup_resp.json()["error"]["code"] == "CONFLICT"

    # Get by ID -> 200
    get_resp = api_client.get(f"/api/v1/cables/{cable_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["length_km"] == pytest.approx(12.5)

    # Partial update -> 200
    patch_resp = api_client.patch(f"/api/v1/cables/{cable_id}", json={"length_km": 14.0})
    assert patch_resp.status_code == 200
    assert patch_resp.json()["length_km"] == pytest.approx(14.0)

    # Invalid payload -> 422 REQUEST_VALIDATION_ERROR
    invalid_resp = api_client.post("/api/v1/cables", json={"name": "x", "rated_voltage_kv": -5})
    assert invalid_resp.status_code == 422
    assert invalid_resp.json()["error"]["code"] == "REQUEST_VALIDATION_ERROR"

    # Delete -> 204, then 404 NOT_FOUND
    del_resp = api_client.delete(f"/api/v1/cables/{cable_id}")
    assert del_resp.status_code == 204

    missing_resp = api_client.get(f"/api/v1/cables/{cable_id}")
    assert missing_resp.status_code == 404
    assert missing_resp.json()["error"]["code"] == "NOT_FOUND"


@pytest.mark.integration
def test_readiness_returns_503_when_database_check_fails(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Readiness probe returns HTTP 503 if SQLite health check fails."""
    from src.api.routes import health as health_module

    def _failing_check(_engine):
        raise DatabaseError("Simulated SQLite outage")

    monkeypatch.setattr(health_module, "database_health_check", _failing_check)

    resp = api_client.get("/health/ready")
    assert resp.status_code == 503
    assert resp.json()["status"] == "unavailable"
    assert resp.json()["database"]["connected"] is False


@pytest.mark.integration
def test_simulation_endpoints(api_client: TestClient) -> None:
    """Verify simulation backend listing, execution, and unavailable adapter handling."""
    backends_resp = api_client.get("/api/v1/simulation/backends")
    assert backends_resp.status_code == 200
    backends = backends_resp.json()["backends"]
    assert any(b["backend_name"] == "python_pi_cascade" and b["available"] for b in backends)
    assert any(b["backend_name"] == "matlab_simulink" for b in backends)

    run_resp = api_client.post(
        "/api/v1/simulation/run",
        json={
            "operating_class": "LG",
            "fault_phases": ["A"],
            "fault_location_km": 4.0,
            "fault_resistance_ohm": 5.0,
            "inception_angle_deg": 90.0,
            "include_waveforms": True,
        },
    )
    assert run_resp.status_code == 200
    body = run_resp.json()
    assert body["metadata"]["operating_class"] == "LG"
    assert body["metadata"]["num_samples"] == 10000
    assert body["metadata"]["sampling_rate_hz"] == pytest.approx(50000.0)
    assert body["metadata"]["is_validated_emt"] is False
    assert body["saved_config_path"] is not None
    assert set(body["waveforms"].keys()) == {"time_s", "Va", "Vb", "Vc", "Ia", "Ib", "Ic"}
    assert len(body["waveforms"]["Ia"]) == 10000

    # Selecting explicit MATLAB adapter when unavailable returns 503 structured error.
    matlab_resp = api_client.post(
        "/api/v1/simulation/run",
        json={"operating_class": "HEALTHY", "adapter": "matlab"},
    )
    assert matlab_resp.status_code == 503
    assert matlab_resp.json()["error"]["code"] == "SIMULATION_ADAPTER_UNAVAILABLE"


@pytest.mark.integration
def test_scenario_generation_endpoint(api_client: TestClient) -> None:
    """Verify Phase 3 scenario batch generation API and simulation linkage."""
    resp = api_client.post(
        "/api/v1/scenarios/generate",
        json={
            "batch_name": "api_test_120",
            "total_samples": 120,
            "random_seed": 123,
            "class_distribution_mode": "balanced",
            "enable_cable_variation": True,
            "cable_variation_pct": 0.05,
            "save_artifacts": True,
            "simulate_preview_count": 2,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    summary = body["summary"]
    assert summary["total_scenarios"] == 120
    assert summary["all_ids_unique"] is True
    assert summary["healthy_null_labels_verified"] is True
    assert all(count == 20 for count in summary["class_distribution"].values())
    assert body["artifacts"] is not None
    assert body["simulation_report"]["total_executed"] == 2
    assert body["simulation_report"]["succeeded"] == 2

    # Invalid custom class_counts sum returns 422 structured error.
    bad_resp = api_client.post(
        "/api/v1/scenarios/generate",
        json={
            "total_samples": 50,
            "class_distribution_mode": "counts",
            "class_counts": {"HEALTHY": 10, "LG": 10},
        },
    )
    assert bad_resp.status_code == 422
    assert bad_resp.json()["error"]["code"] == "VALIDATION_ERROR"


@pytest.mark.integration
def test_agent_jobs_clarification_resume_and_status_endpoints(api_client: TestClient) -> None:
    """Verify Phase 4 AI agent REST endpoints for NL parsing, clarification, resume, and status."""
    # 1. Incomplete NL prompt -> AWAITING_INPUT with clarification questions
    init_resp = api_client.post(
        "/api/v1/agent/jobs",
        json={
            "prompt": "Generate 6 underground cable fault samples",
            "chunk_size": 3,
        },
    )
    assert init_resp.status_code == 200
    init_body = init_resp.json()
    job_id = init_body["job_id"]
    assert init_body["status"] == "AWAITING_INPUT"
    assert len(init_body["clarification_questions"]) >= 1

    # 2. Resume with clarification & max_chunks_per_run=1 -> PAUSED after 3/6
    resume_pause_resp = api_client.post(
        f"/api/v1/agent/jobs/{job_id}/resume",
        json={
            "clarifications": "LG and Healthy classes with varying distances and resistances",
            "max_chunks_per_run": 1,
        },
    )
    assert resume_pause_resp.status_code == 200
    paused_body = resume_pause_resp.json()
    assert paused_body["status"] == "PAUSED"
    assert paused_body["progress"]["accepted_count"] == 3

    # 3. Check progress endpoint and job listing
    status_resp = api_client.get(f"/api/v1/agent/jobs/{job_id}")
    assert status_resp.status_code == 200
    assert status_resp.json()["status"] == "PAUSED"
    assert status_resp.json()["completion_pct"] == pytest.approx(50.0)

    list_resp = api_client.get("/api/v1/agent/jobs")
    assert list_resp.status_code == 200
    assert any(item["job_id"] == job_id for item in list_resp.json())

    # 4. Resume to completion -> COMPLETED with 6/6 samples
    finish_resp = api_client.post(f"/api/v1/agent/jobs/{job_id}/resume", json={})
    assert finish_resp.status_code == 200
    finish_body = finish_resp.json()
    assert finish_body["status"] == "COMPLETED"
    assert finish_body["report"]["accepted_count"] == 6
    assert finish_body["report"]["rejected_count"] == 0

    # 5. Run Phase 5 preprocessing & validation pipeline on the generated dataset
    dataset_npz = finish_body["report"]["saved_dataset_paths"]["dataset_npz_path"]
    manifest_csv = finish_body["report"]["saved_dataset_paths"]["accepted_manifest_csv_path"]
    prep_resp = api_client.post(
        "/api/v1/preprocessing/run",
        json={
            "dataset_npz_path": dataset_npz,
            "manifest_csv_path": manifest_csv,
            "dataset_name": "api_preprocessed_demo",
            "denoising_enabled": True,
            "normalization_method": "z_score",
        },
    )
    assert prep_resp.status_code == 200
    prep_body = prep_resp.json()
    assert prep_body["validation_report"]["valid_count"] == 6
    assert prep_body["validation_report"]["rejected_count"] == 0
    assert prep_body["statistics_report"]["num_samples"] == 6
    assert prep_body["denoising_evaluation"] is not None
    assert "train" in prep_body["saved_paths"]["processed_splits"]

    # 6. Run Phase 6 dataset management, grouped splitting, balancing, and versioned export
    raw_npz = prep_body["saved_paths"]["raw_dataset_npz"]
    raw_manifest = prep_body["saved_paths"]["raw_manifest_csv"]
    manage_resp = api_client.post(
        "/api/v1/datasets/manage",
        json={
            "raw_dataset_path": raw_npz,
            "manifest_path": raw_manifest,
            "dataset_name": "api_managed_release",
            "dataset_version": "v1.0.0",
            "group_by": "auto",
            "balancing_strategy": "oversample",
            "metadata_format": "both",
        },
    )
    assert manage_resp.status_code == 200
    manage_body = manage_resp.json()
    assert manage_body["version_metadata"]["dataset_version"] == "v1.0.0"
    assert manage_body["dataset_report"]["leakage_check_passed"] is True
    assert manage_body["registered_in_sqlite"] is True

    records_resp = api_client.get("/api/v1/datasets/records")
    assert records_resp.status_code == 200
    assert any("api_managed_release_v1.0.0" in rec["name"] for rec in records_resp.json())

    # 7. Run Phase 7 traditional ML baselines on the exact same Phase 6 release split
    # Note: with only 6 total samples in the quick API smoke test, verify graceful training/eval
    # or run on a dedicated 18-sample split if needed; here verify endpoint & saved results!
    base_resp = api_client.post(
        "/api/v1/baselines/run",
        json={
            "release_dir": manage_body["export_dir"],
            "experiment_name": "api_baseline_smoke",
            "rf_n_estimators": 20,
        },
    )
    assert base_resp.status_code == 200
    base_body = base_resp.json()
    assert base_body["split_sizes"] == manage_body["version_metadata"]["split_sizes"]
    assert "random_forest_classifier" in base_body["classification_results"]
    assert "svm_classifier" in base_body["classification_results"]
    assert "test" in base_body["regression_results"]
    assert base_body["registered_in_sqlite"] is True
