"""Simulation orchestration, adapter selection, reproducible config persistence, and reference suite."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import yaml
from sqlalchemy.orm import Session

from src.core.config import AppSettings, get_settings
from src.core.exceptions import SimulationError, SimulationUnavailableError
from src.core.logging import get_logger
from src.db.repositories import SimulationRunRepository
from src.db.schemas import SimulationRunCreate
from src.simulation.base import (
    BaseSimulationEngine,
    OperatingClass,
    SimulationRequest,
    SimulationResult,
)
from src.simulation.matlab_adapter import MatlabSimulinkSimulationEngine
from src.simulation.python_adapter import PythonCableSimulationEngine
from src.simulation.validator import SimulationValidator

logger = get_logger("simulation.runner")


class SimulationService:
    """High-level coordinator executing simulations, validating outputs, and saving configs."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        *,
        python_engine: BaseSimulationEngine | None = None,
        matlab_engine: BaseSimulationEngine | None = None,
        validator: SimulationValidator | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.python_engine = python_engine or PythonCableSimulationEngine()
        if matlab_engine is not None:
            self.matlab_engine = matlab_engine
        else:
            model_path = (
                self.settings.resolve_path(self.settings.simulation.matlab_model_path)
                if self.settings.simulation.matlab_model_path
                else None
            )
            self.matlab_engine = MatlabSimulinkSimulationEngine(model_path=model_path)
        self.validator = validator or SimulationValidator()

    def get_backend_statuses(self) -> list[dict[str, Any]]:
        """Return availability and capabilities for all registered simulation adapters."""
        return [
            {
                **self.matlab_engine.availability_details(),
                "capabilities": self.matlab_engine.get_capabilities(),
            },
            {
                **self.python_engine.availability_details(),
                "capabilities": self.python_engine.get_capabilities(),
            },
        ]

    def select_engine(
        self,
        adapter: Literal["auto", "python", "matlab"] | None = None,
    ) -> BaseSimulationEngine:
        """Resolve which simulation backend to execute."""
        chosen = adapter or self.settings.simulation.adapter
        if chosen == "python":
            return self.python_engine
        if chosen == "matlab":
            if not self.matlab_engine.is_available():
                raise SimulationUnavailableError(
                    "Requested MATLAB/Simulink adapter is unavailable.",
                    details=self.matlab_engine.availability_details(),
                )
            return self.matlab_engine
        # Auto mode: prefer MATLAB/Simulink when configured and available, else Python.
        if self.matlab_engine.is_available():
            logger.info("Auto-selected MATLAB/Simulink simulation adapter.")
            return self.matlab_engine
        logger.info("MATLAB/Simulink unavailable; using Python pi-cascade simulation adapter.")
        return self.python_engine

    def save_reproducible_config(
        self,
        request: SimulationRequest,
        result: SimulationResult,
        *,
        output_dir: Path | None = None,
    ) -> Path:
        """Persist reproducible YAML simulation configuration and JSON metadata snapshot."""
        base_dir = output_dir or self.settings.resolve_path(self.settings.simulation.artifacts_dir)
        run_dir = base_dir / f"{request.operating_class.value.lower()}_{request.simulation_id}"
        run_dir.mkdir(parents=True, exist_ok=True)

        config_payload = {
            "simulation_id": request.simulation_id,
            "reproducibility_hash": result.metadata.reproducibility_hash,
            "backend_name": result.metadata.backend_name,
            "backend_version": result.metadata.backend_version,
            "is_validated_emt": result.metadata.is_validated_emt,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "request": request.model_dump(mode="json"),
        }
        config_file = run_dir / "simulation_config.yaml"
        with config_file.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config_payload, handle, sort_keys=False)

        metadata_file = run_dir / "simulation_metadata.json"
        with metadata_file.open("w", encoding="utf-8") as handle:
            json.dump(result.metadata.model_dump(mode="json"), handle, indent=2)

        logger.info("Saved reproducible simulation config to %s", config_file)
        return config_file

    def run_simulation(
        self,
        request: SimulationRequest,
        *,
        adapter: Literal["auto", "python", "matlab"] | None = None,
        save_config: bool = True,
        output_dir: Path | None = None,
        db_session: Session | None = None,
        cable_profile_id: int | None = None,
    ) -> tuple[SimulationResult, Path | None]:
        """Run a simulation, validate outputs, handle failures, and optionally persist config/DB run."""
        engine = self.select_engine(adapter)
        sim_run_record = None
        sim_repo = SimulationRunRepository(db_session) if db_session is not None else None

        if sim_repo is not None and cable_profile_id is not None:
            sim_run_record = sim_repo.create_from_schema(
                SimulationRunCreate(
                    run_uuid=request.simulation_id,
                    cable_profile_id=cable_profile_id,
                    status="RUNNING",
                    num_samples_requested=1,
                    num_samples_generated=0,
                    sampling_rate_hz=request.sampling_rate_hz,
                    duration_sec=request.duration_sec,
                    parameters_json=request.model_dump(mode="json"),
                )
            )
            sim_repo.update(sim_run_record, {"started_at": datetime.now(timezone.utc)})

        try:
            result = engine.run(request)
            self.validator.validate(request, result)
            saved_config_path = (
                self.save_reproducible_config(request, result, output_dir=output_dir)
                if save_config
                else None
            )
            if sim_repo is not None and sim_run_record is not None:
                sim_repo.update(
                    sim_run_record,
                    {
                        "status": "COMPLETED",
                        "num_samples_generated": 1,
                        "completed_at": datetime.now(timezone.utc),
                    },
                )
            return result, saved_config_path
        except Exception as exc:
            if sim_repo is not None and sim_run_record is not None:
                sim_repo.update(
                    sim_run_record,
                    {
                        "status": "FAILED",
                        "error_message": str(exc),
                        "completed_at": datetime.now(timezone.utc),
                    },
                )
            if isinstance(exc, SimulationError):
                raise
            logger.exception("Unexpected failure during simulation run %s.", request.simulation_id)
            raise SimulationError(
                f"Simulation run failed unexpectedly: {exc}",
                details={"simulation_id": request.simulation_id},
            ) from exc

    def run_reference_suite(
        self,
        *,
        adapter: Literal["auto", "python", "matlab"] | None = None,
        fault_location_km: float = 4.5,
        fault_resistance_ohm: float = 5.0,
        high_r_resistance_ohm: float = 250.0,
        inception_angle_deg: float = 45.0,
        save_config: bool = True,
        output_dir: Path | None = None,
    ) -> dict[OperatingClass, tuple[SimulationResult, Path | None]]:
        """Execute one validated simulation for each of the six operating classes."""
        results: dict[OperatingClass, tuple[SimulationResult, Path | None]] = {}
        for op_class in OperatingClass:
            rf = high_r_resistance_ohm if op_class == OperatingClass.HIGH_R else fault_resistance_ohm
            request = SimulationRequest.from_app_settings(
                self.settings,
                operating_class=op_class,
                fault_location_km=fault_location_km,
                fault_resistance_ohm=rf,
                inception_angle_deg=inception_angle_deg,
            )
            results[op_class] = self.run_simulation(
                request,
                adapter=adapter,
                save_config=save_config,
                output_dir=output_dir,
            )
        return results
