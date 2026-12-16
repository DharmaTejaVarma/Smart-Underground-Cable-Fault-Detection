"""Tests for SQLite engine configuration, ORM models, and repository layer."""

from __future__ import annotations

import pytest
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from src.core.config import AppSettings
from src.core.exceptions import ConflictError, NotFoundError
from src.db.repositories import (
    CableProfileRepository,
    DatasetRecordRepository,
    FaultPredictionRepository,
    ModelArtifactRepository,
    SimulationRunRepository,
)
from src.db.schemas import (
    CableProfileCreate,
    CableProfileUpdate,
    DatasetRecordCreate,
    FaultPredictionCreate,
    ModelArtifactCreate,
    SimulationRunCreate,
)
from src.db.session import database_health_check, initialize_database, seed_default_cable_profile


@pytest.mark.integration
def test_sqlite_schema_initialization_and_pragmas(db_engine: Engine) -> None:
    """Verify all Phase 1 tables exist and SQLite PRAGMAs are active."""
    health = database_health_check(db_engine)

    assert health["connected"] is True
    assert health["dialect"] == "sqlite"
    assert health["foreign_keys_enabled"] is True
    assert health["journal_mode"].lower() == "wal"
    assert health["tables"] == [
        "cable_profiles",
        "dataset_records",
        "fault_prediction_logs",
        "model_artifacts",
        "simulation_runs",
    ]


@pytest.mark.integration
def test_seed_default_cable_profile_is_idempotent(
    db_session: Session,
    test_settings: AppSettings,
) -> None:
    """Seeding twice inserts the default cable profile only once."""
    first = seed_default_cable_profile(db_session, test_settings)
    second = seed_default_cable_profile(db_session, test_settings)

    assert first is not None
    assert first.name == test_settings.cable.default_profile_name
    assert second is None
    assert CableProfileRepository(db_session).count() == 1


@pytest.mark.integration
def test_cable_profile_repository_crud_and_errors(db_session: Session) -> None:
    """Verify create, read, update, delete, conflict, and not-found handling."""
    repo = CableProfileRepository(db_session)

    created = repo.create_from_schema(
        CableProfileCreate(
            name="PILC-33kV-Test",
            cable_type="PILC",
            rated_voltage_kv=33.0,
            length_km=15.0,
            resistance_ohm_per_km=0.11,
            inductance_mh_per_km=0.34,
            capacitance_uf_per_km=0.29,
        )
    )
    assert created.id > 0
    assert repo.get_by_name("PILC-33kV-Test") is not None

    with pytest.raises(ConflictError):
        repo.create_from_schema(
            CableProfileCreate(
                name="PILC-33kV-Test",
                cable_type="PILC",
                rated_voltage_kv=33.0,
                length_km=15.0,
                resistance_ohm_per_km=0.11,
                inductance_mh_per_km=0.34,
                capacitance_uf_per_km=0.29,
            )
        )

    updated = repo.update_from_schema(
        created.id,
        CableProfileUpdate(length_km=18.5, is_active=False),
    )
    assert updated.length_km == pytest.approx(18.5)
    assert updated.is_active is False
    assert repo.list_active() == []

    repo.delete(updated)
    with pytest.raises(NotFoundError):
        repo.get_or_raise(created.id)


@pytest.mark.integration
def test_relational_repositories_and_foreign_key_constraints(
    db_session: Session,
    seeded_cable_profile,
) -> None:
    """Exercise SimulationRun, DatasetRecord, ModelArtifact, and FaultPrediction repositories."""
    sim_repo = SimulationRunRepository(db_session)
    ds_repo = DatasetRecordRepository(db_session)
    model_repo = ModelArtifactRepository(db_session)
    pred_repo = FaultPredictionRepository(db_session)
    cable_repo = CableProfileRepository(db_session)

    sim_run = sim_repo.create_from_schema(
        SimulationRunCreate(
            run_uuid="sim-run-001",
            cable_profile_id=seeded_cable_profile.id,
            status="COMPLETED",
            num_samples_requested=100,
            num_samples_generated=100,
            sampling_rate_hz=20000.0,
            duration_sec=0.2,
            parameters_json={"seed": 42},
        )
    )
    assert sim_repo.get_by_uuid("sim-run-001") is not None
    assert len(sim_repo.list_by_status("COMPLETED")) == 1

    dataset = ds_repo.create_from_schema(
        DatasetRecordCreate(
            name="synthetic-batch-v1",
            simulation_run_id=sim_run.id,
            cable_profile_id=seeded_cable_profile.id,
            split_type="FULL",
            file_path="data/synthetic/batch_v1.parquet",
            file_format="parquet",
            num_samples=100,
            feature_dim=6,
            class_distribution_json={"SLG_A": 50, "NO_FAULT": 50},
        )
    )
    assert ds_repo.get_by_name("synthetic-batch-v1") is not None

    artifact = model_repo.create_from_schema(
        ModelArtifactCreate(
            name="cnn_bilstm",
            version="0.1.0",
            architecture="multitask_1d_cnn_bilstm",
            dataset_id=dataset.id,
            artifact_path="data/artifacts/cnn_bilstm_v0.pt",
            is_production=True,
        )
    )
    prod = model_repo.get_production_model()
    assert prod is not None and prod.id == artifact.id

    prediction = pred_repo.create_from_schema(
        FaultPredictionCreate(
            request_uuid="pred-001",
            cable_profile_id=seeded_cable_profile.id,
            model_artifact_id=artifact.id,
            predicted_fault_type="SLG_A",
            confidence_score=0.97,
            predicted_distance_km=4.25,
            inference_time_ms=11.4,
        )
    )
    assert pred_repo.get_by_request_uuid("pred-001") is not None
    assert len(pred_repo.list_recent(limit=5)) == 1
    assert prediction.predicted_distance_km == pytest.approx(4.25)

    # CableProfile deletion must be blocked by ON DELETE RESTRICT on dataset_records/prediction_logs.
    with pytest.raises(ConflictError):
        cable_repo.delete(seeded_cable_profile)


@pytest.mark.integration
def test_initialize_database_helper(test_settings: AppSettings) -> None:
    """Verify end-to-end initialize_database helper initializes and seeds SQLite."""
    result = initialize_database(test_settings, seed=True)
    assert result["seeded_profile"] == test_settings.cable.default_profile_name
    assert result["health"]["connected"] is True
    assert len(result["tables"]) == 5
