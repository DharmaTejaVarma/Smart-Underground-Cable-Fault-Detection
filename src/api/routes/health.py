"""Health, readiness, and system metadata API endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from src.api.dependencies import get_app_settings, get_db_engine, get_db_session
from src.core.config import AppSettings
from src.core.exceptions import DatabaseError
from src.db.repositories import (
    CableProfileRepository,
    DatasetRecordRepository,
    FaultPredictionRepository,
    ModelArtifactRepository,
    SimulationRunRepository,
)
from src.db.session import database_health_check

router = APIRouter(tags=["System & Health"])


@router.get("/", summary="Service Root")
def read_root(settings: AppSettings = Depends(get_app_settings)) -> dict[str, Any]:
    """Return basic service discovery metadata."""
    return {
        "service": settings.project.name,
        "title": settings.project.full_title,
        "version": settings.project.version,
        "phase": settings.project.phase,
        "docs_url": "/docs",
        "health_url": "/health",
        "readiness_url": "/health/ready",
    }


@router.get("/health", summary="Liveness Probe")
def liveness_probe(settings: AppSettings = Depends(get_app_settings)) -> dict[str, Any]:
    """Return application liveness status."""
    return {
        "status": "ok",
        "service": settings.project.name,
        "version": settings.project.version,
        "environment": settings.project.environment,
        "phase": settings.project.phase,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/health/ready", summary="Readiness Probe")
def readiness_probe(
    settings: AppSettings = Depends(get_app_settings),
    engine: Engine = Depends(get_db_engine),
) -> JSONResponse:
    """Verify application and SQLite database readiness."""
    try:
        db_status = database_health_check(engine)
    except DatabaseError as exc:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "unavailable",
                "service": settings.project.name,
                "database": {"connected": False, "error": exc.message},
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "status": "ready",
            "service": settings.project.name,
            "version": settings.project.version,
            "database": db_status,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )


@router.get("/api/v1/system/info", summary="System Status & Database Summary")
def system_info(
    settings: AppSettings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Return project lifecycle status, module readiness, and SQLite table counts."""
    counts = {
        "cable_profiles": CableProfileRepository(session).count(),
        "simulation_runs": SimulationRunRepository(session).count(),
        "dataset_records": DatasetRecordRepository(session).count(),
        "model_artifacts": ModelArtifactRepository(session).count(),
        "fault_prediction_logs": FaultPredictionRepository(session).count(),
    }
    m_repo = ModelArtifactRepository(session)
    prod_art = m_repo.get_production_model()
    if prod_art is None:
        all_arts = m_repo.list_all()
        prod_art = max(all_arts, key=lambda a: a.created_at) if all_arts else None
    current_model = (
        {
            "name": prod_art.name,
            "version": prod_art.version,
            "architecture": prod_art.architecture,
            "framework": prod_art.framework,
            "is_production": bool(prod_art.is_production),
            "artifact_path": prod_art.artifact_path,
        }
        if prod_art is not None
        else None
    )
    return {
        "project": settings.project.model_dump(),
        "modules": {
            "core_config": "ready",
            "logging_and_errors": "ready",
            "sqlite_database": "ready",
            "fastapi_backend": "ready",
            "streamlit_dashboard": "ready",
            "simulation": "ready",
            "scenario_generator": "ready",
            "synthetic_dataset": "ready",
            "ai_agent": "ready",
            "preprocessing": "ready",
            "data_validation": "ready",
            "dataset_management": "ready",
            "baseline_models": "ready",
            "deep_learning": "ready",
            "scientific_evaluation": "ready",
            "service_layers_and_job_queue": "ready",
        },
        "database_counts": counts,
        "current_model": current_model,
    }


@router.get("/api/v1/system/config", summary="Active Configuration Snapshot")
def system_config(settings: AppSettings = Depends(get_app_settings)) -> dict[str, Any]:
    """Return active configuration sections loaded from config.yaml and environment."""
    return {
        "cable": settings.cable.model_dump(),
        "simulation": settings.simulation.model_dump(),
        "dataset": settings.dataset.model_dump(),
        "model": settings.model.model_dump(),
        "logging": settings.logging.model_dump(),
        "api": settings.api.model_dump(),
    }
