"""Service layer for cable fault simulation submission, waveform file storage, and retrieval."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Literal
import uuid

import numpy as np
from sqlalchemy.orm import Session, sessionmaker

from src.core.config import AppSettings, get_settings
from src.core.exceptions import ConflictError, NotFoundError
from src.db.repositories import CableProfileRepository, SimulationRunRepository
from src.db.schemas import SimulationRunCreate
from src.services.job_queue import BackgroundJobManager, JobExecutionContext
from src.simulation.base import CHANNEL_NAMES
from src.simulation import (
    SimulationRequest,
    SimulationResult,
    SimulationService,
)


class SimulationAppService:
    """Orchestrates synchronous/asynchronous cable simulations with SQLite & NPZ persistence."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        *,
        job_manager: BackgroundJobManager | None = None,
        session_factory: sessionmaker[Any] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.job_manager = job_manager
        self.session_factory = session_factory

    def _artifact_dir(self, sim_request: SimulationRequest) -> Path:
        base_dir = self.settings.resolve_path(self.settings.simulation.artifacts_dir)
        return base_dir / f"{sim_request.operating_class.value.lower()}_{sim_request.simulation_id}"

    def _save_waveforms_npz(
        self,
        run_dir: Path,
        result: SimulationResult,
    ) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        npz_path = run_dir / "waveforms.npz"
        np.savez_compressed(
            npz_path,
            time_s=result.time_s.astype(np.float64),
            waveforms=result.to_array().astype(np.float64),
            channel_names=np.asarray(list(CHANNEL_NAMES)),
        )
        return npz_path

    def _resolve_profile_id(self, session: Session, requested_id: int | None) -> int:
        if requested_id is not None:
            return requested_id
        active = CableProfileRepository(session).list_active()
        if not active:
            raise NotFoundError("No active cable profile found in SQLite.")
        return int(active[0].id)

    def _execute_and_persist(
        self,
        sim_request: SimulationRequest,
        *,
        adapter: Literal["auto", "python", "matlab"] | None,
        cable_profile_id: int | None,
        db_session: Session | None,
        include_waveforms: bool = False,
    ) -> dict[str, Any]:
        engine_svc = SimulationService(self.settings)
        engine = engine_svc.select_engine(adapter)

        sim_repo = SimulationRunRepository(db_session) if db_session is not None else None
        run_row = None
        profile_id = (
            self._resolve_profile_id(db_session, cable_profile_id)
            if db_session is not None
            else None
        )

        if sim_repo is not None and profile_id is not None:
            existing = sim_repo.get_by_uuid(sim_request.simulation_id)
            if existing is None:
                run_row = sim_repo.create_from_schema(
                    SimulationRunCreate(
                        run_uuid=sim_request.simulation_id,
                        cable_profile_id=profile_id,
                        status="RUNNING",
                        num_samples_requested=1,
                        num_samples_generated=0,
                        sampling_rate_hz=sim_request.sampling_rate_hz,
                        duration_sec=sim_request.duration_sec,
                        parameters_json={"request": sim_request.model_dump(mode="json")},
                        started_at=datetime.now(timezone.utc),
                    )
                )
            else:
                run_row = existing

        try:
            result = engine.run(sim_request)
            engine_svc.validator.validate(sim_request, result)

            run_dir = self._artifact_dir(sim_request)
            config_path = engine_svc.save_reproducible_config(
                sim_request, result, output_dir=self.settings.resolve_path(self.settings.simulation.artifacts_dir)
            )
            npz_path = self._save_waveforms_npz(run_dir, result)
            meta_path = run_dir / "simulation_metadata.json"

            if sim_repo is not None and run_row is not None:
                sim_repo.update(
                    run_row,
                    {
                        "status": "COMPLETED",
                        "num_samples_generated": 1,
                        "completed_at": datetime.now(timezone.utc),
                        "parameters_json": {
                            "request": sim_request.model_dump(mode="json"),
                            "metadata": result.metadata.model_dump(mode="json"),
                            "artifacts": {
                                "run_dir": str(run_dir),
                                "config_yaml": str(config_path),
                                "metadata_json": str(meta_path),
                                "waveforms_npz": str(npz_path),
                            },
                        },
                    },
                )

            payload: dict[str, Any] = {
                "simulation_id": sim_request.simulation_id,
                "status": "COMPLETED",
                "metadata": result.metadata.model_dump(mode="json"),
                "saved_config_path": str(config_path),
                "waveforms_npz_path": str(npz_path),
            }
            if include_waveforms:
                payload["waveforms"] = {
                    "time_s": result.time_s.tolist(),
                    **{name: arr.tolist() for name, arr in result.channel_dict().items()},
                }
            return payload
        except Exception as exc:
            if sim_repo is not None and run_row is not None:
                sim_repo.update(
                    run_row,
                    {
                        "status": "FAILED",
                        "error_message": str(exc),
                        "completed_at": datetime.now(timezone.utc),
                    },
                )
            raise

    def submit_simulation(
        self,
        sim_request: SimulationRequest,
        *,
        adapter: Literal["auto", "python", "matlab"] | None = None,
        cable_profile_id: int | None = None,
        persist_to_db: bool = True,
        run_async: bool = False,
        include_waveforms: bool = False,
        session: Session | None = None,
    ) -> dict[str, Any]:
        """Execute or enqueue a simulation run and track artifacts in SQLite + NPZ files."""
        if not run_async or self.job_manager is None:
            return self._execute_and_persist(
                sim_request,
                adapter=adapter,
                cable_profile_id=cable_profile_id,
                db_session=session if persist_to_db else None,
                include_waveforms=include_waveforms,
            )

        if self.session_factory is not None and persist_to_db:
            with self.session_factory() as db_sess:
                profile_id = self._resolve_profile_id(db_sess, cable_profile_id)
                SimulationRunRepository(db_sess).create_from_schema(
                    SimulationRunCreate(
                        run_uuid=sim_request.simulation_id,
                        cable_profile_id=profile_id,
                        status="PENDING",
                        num_samples_requested=1,
                        num_samples_generated=0,
                        sampling_rate_hz=sim_request.sampling_rate_hz,
                        duration_sec=sim_request.duration_sec,
                        parameters_json={"request": sim_request.model_dump(mode="json")},
                    )
                )
                db_sess.commit()

        def _worker(ctx: JobExecutionContext) -> dict[str, Any]:
            if ctx.is_cancelled():
                return {"status": "CANCELLED", "current_stage": "cancelled_before_start"}
            if self.session_factory is not None and persist_to_db:
                with self.session_factory() as worker_sess:
                    res = self._execute_and_persist(
                        sim_request,
                        adapter=adapter,
                        cable_profile_id=cable_profile_id,
                        db_session=worker_sess,
                        include_waveforms=False,
                    )
                    worker_sess.commit()
            else:
                res = self._execute_and_persist(
                    sim_request,
                    adapter=adapter,
                    cable_profile_id=cable_profile_id,
                    db_session=None,
                    include_waveforms=False,
                )
            return {
                "status": "COMPLETED",
                "progress_pct": 100.0,
                "current_stage": "completed",
                "metadata_updates": {"simulation_id": res["simulation_id"]},
            }

        info = self.job_manager.submit(
            "simulation",
            _worker,
            job_id=f"sim-{sim_request.simulation_id or uuid.uuid4().hex[:8]}",
            metadata={"simulation_id": sim_request.simulation_id},
        )
        return {
            "simulation_id": sim_request.simulation_id,
            "job_id": info.job_id,
            "status": "PENDING",
            "execution_mode": "async",
        }

    def list_runs(self, session: Session, *, limit: int = 50) -> list[dict[str, Any]]:
        """List recent simulation runs stored in SQLite."""
        runs = SimulationRunRepository(session).list_all(limit=limit)
        items: list[dict[str, Any]] = []
        for r in runs:
            meta = (r.parameters_json or {}).get("metadata", {})
            items.append(
                {
                    "id": r.id,
                    "simulation_id": r.run_uuid,
                    "status": r.status,
                    "operating_class": meta.get("operating_class"),
                    "fault_location_km": meta.get("fault_location_km"),
                    "fault_resistance_ohm": meta.get("fault_resistance_ohm"),
                    "sampling_rate_hz": r.sampling_rate_hz,
                    "duration_sec": r.duration_sec,
                    "error_message": r.error_message,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                    "completed_at": r.completed_at.isoformat() if r.completed_at else None,
                }
            )
        return items

    def get_status(self, simulation_id: str, session: Session) -> dict[str, Any]:
        """Retrieve SQLite execution status and artifact references for ``simulation_id``."""
        row = SimulationRunRepository(session).get_by_uuid(simulation_id)
        if row is None:
            raise NotFoundError(
                f"Simulation run '{simulation_id}' not found.",
                details={"simulation_id": simulation_id},
            )
        params = row.parameters_json or {}
        return {
            "simulation_id": row.run_uuid,
            "status": row.status,
            "num_samples_requested": row.num_samples_requested,
            "num_samples_generated": row.num_samples_generated,
            "sampling_rate_hz": row.sampling_rate_hz,
            "duration_sec": row.duration_sec,
            "error_message": row.error_message,
            "started_at": row.started_at.isoformat() if row.started_at else None,
            "completed_at": row.completed_at.isoformat() if row.completed_at else None,
            "metadata": params.get("metadata"),
            "artifacts": params.get("artifacts"),
        }

    def get_results(self, simulation_id: str, session: Session) -> dict[str, Any]:
        """Load persisted six-channel waveforms (.npz) and metadata for a completed simulation."""
        row = SimulationRunRepository(session).get_by_uuid(simulation_id)
        if row is None:
            raise NotFoundError(
                f"Simulation run '{simulation_id}' not found.",
                details={"simulation_id": simulation_id},
            )
        if row.status != "COMPLETED":
            raise ConflictError(
                f"Simulation '{simulation_id}' results unavailable while status='{row.status}'.",
                details={"simulation_id": simulation_id, "status": row.status, "error": row.error_message},
            )

        params = row.parameters_json or {}
        artifacts = params.get("artifacts") or {}
        npz_str = artifacts.get("waveforms_npz")
        if not npz_str or not Path(npz_str).exists():
            raise NotFoundError(
                f"Saved waveform file missing for simulation '{simulation_id}'.",
                details={"simulation_id": simulation_id, "expected_path": npz_str},
            )

        with np.load(npz_str, allow_pickle=False) as arc:
            time_s = np.asarray(arc["time_s"], dtype=np.float64)
            wf = np.asarray(arc["waveforms"], dtype=np.float64)
            ch_names = [str(c) for c in arc["channel_names"].tolist()]

        meta = params.get("metadata")
        if meta is None and artifacts.get("metadata_json") and Path(artifacts["metadata_json"]).exists():
            meta = json.loads(Path(artifacts["metadata_json"]).read_text(encoding="utf-8"))

        channel_dict = {ch_names[idx]: wf[:, idx].tolist() for idx in range(len(ch_names))}
        return {
            "simulation_id": simulation_id,
            "status": row.status,
            "metadata": meta,
            "artifacts": artifacts,
            "waveforms": {
                "time_s": time_s.tolist(),
                **channel_dict,
            },
        }
