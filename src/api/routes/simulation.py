"""Electrical cable fault simulation API endpoints."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.orm import Session, sessionmaker

from src.api.dependencies import (
    get_app_settings,
    get_db_session,
    get_job_manager,
    get_session_factory,
)
from src.core.config import AppSettings
from src.core.exceptions import DomainValidationError
from src.db.repositories import CableProfileRepository
from src.services import BackgroundJobManager, SimulationAppService
from src.simulation import (
    OperatingClass,
    SimulationMetadata,
    SimulationRequest,
    SimulationService,
)

router = APIRouter(prefix="/api/v1/simulation", tags=["Electrical Simulation"])


class SimulationRunApiRequest(BaseModel):
    """HTTP request payload for executing a single cable simulation."""

    operating_class: OperatingClass
    fault_phases: tuple[Literal["A", "B", "C"], ...] | None = None
    fault_location_km: float | None = Field(default=None, gt=0)
    fault_resistance_ohm: float | None = Field(default=None, gt=0)
    ground_resistance_ohm: float | None = Field(default=None, gt=0)
    inception_angle_deg: float = Field(default=0.0, ge=0.0, le=360.0)
    load_power_mw: float | None = Field(default=None, gt=0)
    load_power_factor: float | None = Field(default=None, gt=0.1, le=1.0)
    sampling_rate_hz: float | None = Field(default=None, gt=0)
    duration_sec: float | None = Field(default=None, gt=0)
    measurement_end: Literal["sending", "receiving"] | None = None
    adapter: Literal["auto", "python", "matlab"] | None = None
    enforce_resistance_bounds: bool = True
    save_config: bool = True
    persist_to_db: bool = True
    cable_profile_id: int | None = Field(default=None, gt=0)
    include_waveforms: bool = False
    run_async: bool = False


class SimulationRunApiResponse(BaseModel):
    """HTTP response containing simulation metadata, config artifact path, and optional waveforms."""

    metadata: SimulationMetadata
    saved_config_path: str | None = None
    waveforms: dict[str, list[float]] | None = None


@router.get("/backends", summary="List Available Simulation Adapters")
def list_simulation_backends(
    settings: AppSettings = Depends(get_app_settings),
) -> dict[str, Any]:
    """Return availability diagnostics and capabilities for simulation backends."""
    service = SimulationService(settings)
    return {
        "configured_adapter": settings.simulation.adapter,
        "backends": service.get_backend_statuses(),
    }


@router.post(
    "/run",
    response_model=SimulationRunApiResponse,
    status_code=status.HTTP_200_OK,
    summary="Execute Cable Fault Simulation",
)
def run_cable_simulation(
    payload: SimulationRunApiRequest,
    settings: AppSettings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
) -> SimulationRunApiResponse:
    """Execute one six-channel underground cable simulation and return validated metadata."""
    try:
        sim_request = SimulationRequest.from_app_settings(
            settings,
            operating_class=payload.operating_class,
            fault_phases=payload.fault_phases,
            fault_location_km=payload.fault_location_km,
            fault_resistance_ohm=payload.fault_resistance_ohm,
            ground_resistance_ohm=payload.ground_resistance_ohm,
            inception_angle_deg=payload.inception_angle_deg,
            load_power_mw=payload.load_power_mw,
            load_power_factor=payload.load_power_factor,
            sampling_rate_hz=payload.sampling_rate_hz,
            duration_sec=payload.duration_sec,
            measurement_end=payload.measurement_end,
            enforce_resistance_bounds=payload.enforce_resistance_bounds,
        )
    except ValidationError as exc:
        raise DomainValidationError(
            "Invalid simulation request parameters.",
            details=exc.errors(),
        ) from exc

    profile_id = payload.cable_profile_id
    if payload.persist_to_db and profile_id is None:
        active_profiles = CableProfileRepository(session).list_active()
        if active_profiles:
            profile_id = active_profiles[0].id

    service = SimulationService(settings)
    result, config_path = service.run_simulation(
        sim_request,
        adapter=payload.adapter,
        save_config=payload.save_config,
        db_session=session if payload.persist_to_db else None,
        cable_profile_id=profile_id,
    )

    waveforms: dict[str, list[float]] | None = None
    if payload.include_waveforms:
        waveforms = {
            "time_s": result.time_s.tolist(),
            **{name: arr.tolist() for name, arr in result.channel_dict().items()},
        }

    return SimulationRunApiResponse(
        metadata=result.metadata,
        saved_config_path=str(config_path) if config_path is not None else None,
        waveforms=waveforms,
    )


@router.post(
    "/submit",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit Simulation Configuration (Sync or Async with NPZ Storage)",
)
def submit_simulation_job(
    payload: SimulationRunApiRequest,
    settings: AppSettings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
    job_manager: BackgroundJobManager = Depends(get_job_manager),
    session_factory: sessionmaker[Session] = Depends(get_session_factory),
) -> dict[str, Any]:
    """Submit a simulation configuration, persist waveform arrays to .npz, and log run in SQLite."""
    try:
        sim_request = SimulationRequest.from_app_settings(
            settings,
            operating_class=payload.operating_class,
            fault_phases=payload.fault_phases,
            fault_location_km=payload.fault_location_km,
            fault_resistance_ohm=payload.fault_resistance_ohm,
            ground_resistance_ohm=payload.ground_resistance_ohm,
            inception_angle_deg=payload.inception_angle_deg,
            load_power_mw=payload.load_power_mw,
            load_power_factor=payload.load_power_factor,
            sampling_rate_hz=payload.sampling_rate_hz,
            duration_sec=payload.duration_sec,
            measurement_end=payload.measurement_end,
            enforce_resistance_bounds=payload.enforce_resistance_bounds,
        )
    except ValidationError as exc:
        raise DomainValidationError(
            "Invalid simulation request parameters.",
            details=exc.errors(),
        ) from exc

    svc = SimulationAppService(
        settings, job_manager=job_manager, session_factory=session_factory
    )
    return svc.submit_simulation(
        sim_request,
        adapter=payload.adapter,
        cable_profile_id=payload.cable_profile_id,
        persist_to_db=payload.persist_to_db,
        run_async=payload.run_async,
        include_waveforms=payload.include_waveforms,
        session=session,
    )


@router.get("/runs", summary="List Stored Simulation Runs")
def list_simulation_runs(
    limit: int = 50,
    settings: AppSettings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
) -> list[dict[str, Any]]:
    """List recent simulation runs tracked in SQLite."""
    return SimulationAppService(settings).list_runs(session, limit=limit)


@router.get("/{simulation_id}/status", summary="Retrieve Simulation Status")
def get_simulation_status(
    simulation_id: str,
    settings: AppSettings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Retrieve status and saved artifact paths for a submitted simulation run."""
    return SimulationAppService(settings).get_status(simulation_id, session)


@router.get("/{simulation_id}/results", summary="Retrieve Simulation Waveforms & Metadata")
def get_simulation_results(
    simulation_id: str,
    settings: AppSettings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Load persisted six-channel waveforms and metadata for a completed simulation."""
    return SimulationAppService(settings).get_results(simulation_id, session)
