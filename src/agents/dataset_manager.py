"""Resumable job checkpoint manager, accepted dataset saver, and report generator."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from src.agents.state import (
    AgentProgressSnapshot,
    AgentWorkflowState,
    DatasetGenerationReport,
    JobStatus,
)
from src.core.config import AppSettings, get_settings
from src.core.exceptions import NotFoundError
from src.core.logging import get_logger
from src.dataset.labeling import OPERATING_CLASS_ORDER
from src.dataset.scenario_builder import FaultScenario
from src.db.repositories import CableProfileRepository, DatasetRecordRepository
from src.db.schemas import DatasetRecordCreate
from src.simulation.base import CHANNEL_NAMES, SimulationResult

logger = get_logger("agents.dataset_manager")


class DatasetManager:
    """Handles resumable job checkpoints, accepted waveform storage, and reporting."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        *,
        jobs_root_dir: Path | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.jobs_root_dir = jobs_root_dir or self.settings.resolve_path(
            Path(self.settings.dataset.artifacts_dir) / "agent_jobs"
        )
        self.jobs_root_dir.mkdir(parents=True, exist_ok=True)

    def job_dir(self, job_id: str) -> Path:
        path = self.jobs_root_dir / job_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def accepted_samples_dir(self, job_id: str) -> Path:
        path = self.job_dir(job_id) / "accepted_samples"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_checkpoint(self, state: AgentWorkflowState) -> Path:
        """Persist current workflow state and progress snapshot for resumable execution."""
        job_id = state["job_id"]
        job_path = self.job_dir(job_id)

        state_file = job_path / "job_state.json"
        with state_file.open("w", encoding="utf-8") as handle:
            json.dump(dict(state), handle, indent=2, default=str)

        snapshot = self.build_progress_snapshot(state)
        progress_file = job_path / "progress.json"
        with progress_file.open("w", encoding="utf-8") as handle:
            json.dump(snapshot.model_dump(mode="json"), handle, indent=2)

        return state_file

    def load_checkpoint(self, job_id: str) -> AgentWorkflowState:
        """Load a previously checkpointed workflow state for resuming."""
        state_file = self.jobs_root_dir / job_id / "job_state.json"
        if not state_file.exists():
            raise NotFoundError(
                f"Agent job '{job_id}' was not found.",
                details={"job_id": job_id},
            )
        with state_file.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return AgentWorkflowState(**data)

    def get_progress(self, job_id: str) -> AgentProgressSnapshot:
        """Read current job progress snapshot from disk."""
        progress_file = self.jobs_root_dir / job_id / "progress.json"
        if not progress_file.exists():
            raise NotFoundError(
                f"Progress snapshot for job '{job_id}' was not found.",
                details={"job_id": job_id},
            )
        with progress_file.open("r", encoding="utf-8") as handle:
            return AgentProgressSnapshot.model_validate(json.load(handle))

    def list_jobs(self) -> list[AgentProgressSnapshot]:
        """List all persisted agent jobs ordered newest first."""
        snapshots: list[AgentProgressSnapshot] = []
        if not self.jobs_root_dir.exists():
            return snapshots
        for child in self.jobs_root_dir.iterdir():
            progress_file = child / "progress.json"
            if child.is_dir() and progress_file.exists():
                with progress_file.open("r", encoding="utf-8") as handle:
                    snapshots.append(AgentProgressSnapshot.model_validate(json.load(handle)))
        snapshots.sort(key=lambda s: s.updated_at_utc, reverse=True)
        return snapshots

    @staticmethod
    def build_progress_snapshot(state: AgentWorkflowState) -> AgentProgressSnapshot:
        """Build an AgentProgressSnapshot from workflow state."""
        parsed = state.get("parsed_request") or {}
        total_req = int(parsed.get("total_samples") or state.get("total_scenarios") or 0)
        total_scenarios = int(state.get("total_scenarios") or 0)
        accepted = state.get("accepted_records") or []
        rejected = state.get("rejected_records") or []
        attempted = len(accepted) + len(rejected)
        denom = total_scenarios if total_scenarios > 0 else total_req
        pct = round((attempted / denom) * 100.0, 2) if denom > 0 else 0.0

        return AgentProgressSnapshot(
            job_id=state["job_id"],
            dataset_name=state.get("dataset_name") or f"dataset_{state['job_id']}",
            status=JobStatus(state.get("status", JobStatus.PENDING.value)),
            current_stage=state.get("current_stage", "init"),
            raw_prompt=state.get("raw_prompt", ""),
            total_requested=total_req,
            scenarios_generated=total_scenarios,
            attempted_count=attempted,
            accepted_count=len(accepted),
            rejected_count=len(rejected),
            total_retries=int(state.get("total_retries", 0)),
            completion_pct=pct,
            clarification_questions=list(state.get("clarification_questions", [])),
            errors=list(state.get("errors", [])),
        )

    def save_accepted_sample(
        self,
        job_id: str,
        scenario: FaultScenario,
        result: SimulationResult,
    ) -> Path:
        """Incrementally store an accepted six-channel waveform and metadata archive."""
        sample_path = self.accepted_samples_dir(job_id) / f"{scenario.scenario_id}.npz"
        np.savez_compressed(
            sample_path,
            time_s=result.time_s.astype(np.float64),
            waveforms=result.to_array().astype(np.float32),
        )
        return sample_path

    def save_dataset(
        self,
        *,
        job_id: str,
        dataset_name: str,
        accepted_records: list[dict[str, Any]],
        rejected_records: list[dict[str, Any]],
        scenarios_by_id: dict[str, FaultScenario],
        output_dir: Path | None = None,
        db_session: Session | None = None,
    ) -> dict[str, Any]:
        """Consolidate ONLY genuinely accepted samples into a structured dataset bundle."""
        target_dir = output_dir or (self.job_dir(job_id) / "dataset")
        target_dir.mkdir(parents=True, exist_ok=True)

        accepted_dir = self.accepted_samples_dir(job_id)
        rows: list[dict[str, Any]] = []
        waveform_tensors: list[np.ndarray] = []
        class_indices: list[int] = []
        distances_km: list[float] = []
        scenario_ids: list[str] = []

        for rec in accepted_records:
            sid = rec["scenario_id"]
            npz_file = accepted_dir / f"{sid}.npz"
            scenario = scenarios_by_id.get(sid)
            if scenario is None or not npz_file.exists():
                raise FileNotFoundError(
                    f"Accepted waveform artifact missing for scenario '{sid}' at {npz_file}."
                )
            with np.load(npz_file) as data:
                waveform_tensors.append(data["waveforms"])

            flat = scenario.to_flat_record()
            flat["waveform_file"] = str(npz_file)
            flat["backend_name"] = rec.get("backend_name")
            flat["attempts"] = rec.get("attempts")
            rows.append(flat)

            scenario_ids.append(sid)
            class_indices.append(scenario.label.class_index)
            distances_km.append(
                float(scenario.label.fault_location_km)
                if scenario.label.fault_location_km is not None
                else np.nan
            )

        manifest_df = pd.DataFrame(rows)
        manifest_csv = target_dir / "accepted_manifest.csv"
        manifest_df.to_csv(manifest_csv, index=False)

        manifest_parquet: Path | None = None
        if len(manifest_df) > 0:
            try:
                pq_path = target_dir / "accepted_manifest.parquet"
                manifest_df.to_parquet(pq_path, index=False)
                manifest_parquet = pq_path
            except Exception as exc:
                logger.warning("Parquet export skipped (%s).", exc)

        dataset_npz = target_dir / "dataset.npz"
        if waveform_tensors:
            x_arr = np.stack(waveform_tensors, axis=0)
            y_cls = np.asarray(class_indices, dtype=np.int64)
            y_dist = np.asarray(distances_km, dtype=np.float32)
            sid_arr = np.asarray(scenario_ids)
        else:
            x_arr = np.empty((0, 0, len(CHANNEL_NAMES)), dtype=np.float32)
            y_cls = np.empty((0,), dtype=np.int64)
            y_dist = np.empty((0,), dtype=np.float32)
            sid_arr = np.empty((0,), dtype=str)

        np.savez_compressed(
            dataset_npz,
            X=x_arr,
            y_class=y_cls,
            y_distance_km=y_dist,
            scenario_ids=sid_arr,
            channel_names=np.asarray(CHANNEL_NAMES),
        )

        rejected_file = target_dir / "rejected_samples.json"
        with rejected_file.open("w", encoding="utf-8") as handle:
            json.dump(rejected_records, handle, indent=2)

        paths: dict[str, Any] = {
            "dataset_dir": str(target_dir),
            "dataset_npz_path": str(dataset_npz),
            "accepted_manifest_csv_path": str(manifest_csv),
            "accepted_manifest_parquet_path": (
                str(manifest_parquet) if manifest_parquet is not None else None
            ),
            "rejected_samples_json_path": str(rejected_file),
            "accepted_tensor_shape": list(x_arr.shape),
        }

        if db_session is not None and len(accepted_records) > 0:
            active_profiles = CableProfileRepository(db_session).list_active()
            if active_profiles:
                class_counts: dict[str, int] = {}
                for row in rows:
                    op = row["operating_class"]
                    class_counts[op] = class_counts.get(op, 0) + 1
                ds_repo = DatasetRecordRepository(db_session)
                unique_name = f"{dataset_name}_{job_id}"
                if ds_repo.get_by_name(unique_name) is None:
                    ds_repo.create_from_schema(
                        DatasetRecordCreate(
                            name=unique_name,
                            cable_profile_id=active_profiles[0].id,
                            split_type="FULL",
                            file_path=str(dataset_npz),
                            file_format="npz",
                            num_samples=len(accepted_records),
                            feature_dim=len(CHANNEL_NAMES),
                            class_distribution_json=class_counts,
                            metadata_json={
                                "job_id": job_id,
                                "rejected_count": len(rejected_records),
                                "tensor_shape": list(x_arr.shape),
                            },
                        )
                    )
                    paths["registered_in_sqlite"] = True

        return paths

    def generate_report(
        self,
        state: AgentWorkflowState,
    ) -> DatasetGenerationReport:
        """Build, save, and return the final DatasetGenerationReport."""
        job_id = state["job_id"]
        parsed = state.get("parsed_request") or {}
        accepted = state.get("accepted_records") or []
        rejected = state.get("rejected_records") or []
        total_requested = int(parsed.get("total_samples") or state.get("total_scenarios") or 0)
        scenarios_generated = int(state.get("total_scenarios") or 0)

        class_dist: dict[str, int] = {op.value: 0 for op in OPERATING_CLASS_ORDER}
        for rec in accepted:
            op = rec.get("operating_class")
            if op:
                class_dist[op] = class_dist.get(op, 0) + 1

        started_raw = state.get("started_at_utc")
        started_dt = (
            datetime.fromisoformat(started_raw)
            if started_raw
            else datetime.now(timezone.utc)
        )
        completed_dt = datetime.now(timezone.utc)
        duration = max(0.0, (completed_dt - started_dt).total_seconds())

        status = JobStatus(state.get("status", JobStatus.FAILED.value))
        report = DatasetGenerationReport(
            job_id=job_id,
            dataset_name=state.get("dataset_name") or f"dataset_{job_id}",
            status=status,
            raw_prompt=state.get("raw_prompt", ""),
            total_requested=total_requested,
            scenarios_generated=scenarios_generated,
            total_attempted=len(accepted) + len(rejected),
            accepted_count=len(accepted),
            rejected_count=len(rejected),
            total_retries=int(state.get("total_retries", 0)),
            accepted_class_distribution=class_dist,
            rejected_samples=rejected,
            saved_dataset_paths=state.get("saved_dataset_paths"),
            warnings=list(state.get("warnings", [])),
            errors=list(state.get("errors", [])),
            started_at_utc=started_dt,
            completed_at_utc=completed_dt,
            duration_sec=round(duration, 4),
        )

        report_file = self.job_dir(job_id) / "report.json"
        with report_file.open("w", encoding="utf-8") as handle:
            json.dump(report.model_dump(mode="json"), handle, indent=2)

        return report
