"""Service layer for AI synthetic dataset generation jobs, progress, reports, and cancellation."""

from __future__ import annotations

from typing import Any, Literal
import uuid

from sqlalchemy.orm import sessionmaker

from src.agents import (
    AgentExecutionOutput,
    AgentProgressSnapshot,
    DatasetGenerationAgent,
    DatasetGenerationReport,
    JobStatus,
)
from src.core.config import AppSettings, get_settings
from src.core.exceptions import ConflictError, NotFoundError
from src.services.job_queue import (
    BackgroundJobInfo,
    BackgroundJobManager,
    BackgroundJobStatus,
    JobExecutionContext,
)


class GenerationService:
    """Coordinates dataset generation jobs synchronously or via BackgroundJobManager."""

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

    def create_job(
        self,
        *,
        prompt: str,
        job_id: str | None = None,
        clarifications: dict[str, Any] | str | None = None,
        dataset_name: str | None = None,
        adapter: Literal["auto", "python", "matlab"] | None = None,
        max_retries: int = 2,
        chunk_size: int = 25,
        max_chunks_per_run: int | None = None,
        persist_to_db: bool = True,
        run_async: bool = False,
    ) -> dict[str, Any]:
        """Start dataset generation job asynchronously in the job queue or synchronously."""
        resolved_job_id = job_id or f"gen-{uuid.uuid4().hex[:10]}"
        if not run_async or self.job_manager is None:
            agent = DatasetGenerationAgent(self.settings)
            if persist_to_db and self.session_factory is not None:
                with self.session_factory() as session:
                    out = agent.run(
                        prompt,
                        job_id=resolved_job_id,
                        clarifications=clarifications,
                        dataset_name=dataset_name,
                        adapter=adapter,
                        max_retries=max_retries,
                        chunk_size=chunk_size,
                        max_chunks_per_run=max_chunks_per_run,
                        persist_to_db=persist_to_db,
                        db_session=session,
                    )
                    session.commit()
            else:
                out = agent.run(
                    prompt,
                    job_id=resolved_job_id,
                    clarifications=clarifications,
                    dataset_name=dataset_name,
                    adapter=adapter,
                    max_retries=max_retries,
                    chunk_size=chunk_size,
                    max_chunks_per_run=max_chunks_per_run,
                    persist_to_db=False,
                )
            return {
                "execution_mode": "sync",
                "job_id": out.job_id,
                "status": out.status.value,
                "progress": out.progress.model_dump(mode="json"),
                "clarification_questions": out.clarification_questions,
                "report": out.report.model_dump(mode="json") if out.report else None,
                "errors": out.errors,
            }

        def _worker(ctx: JobExecutionContext) -> dict[str, Any]:
            agent = DatasetGenerationAgent(self.settings)
            if persist_to_db and self.session_factory is not None:
                with self.session_factory() as session:
                    out: AgentExecutionOutput = agent.run(
                        prompt,
                        job_id=resolved_job_id,
                        clarifications=clarifications,
                        dataset_name=dataset_name,
                        adapter=adapter,
                        max_retries=max_retries,
                        chunk_size=chunk_size,
                        max_chunks_per_run=max_chunks_per_run,
                        persist_to_db=persist_to_db,
                        db_session=session,
                        cancel_check=ctx.is_cancelled,
                    )
                    session.commit()
            else:
                out = agent.run(
                    prompt,
                    job_id=resolved_job_id,
                    clarifications=clarifications,
                    dataset_name=dataset_name,
                    adapter=adapter,
                    max_retries=max_retries,
                    chunk_size=chunk_size,
                    max_chunks_per_run=max_chunks_per_run,
                    persist_to_db=False,
                    cancel_check=ctx.is_cancelled,
                )
            mapped_status = (
                out.status.value
                if out.status.value in BackgroundJobStatus.__members__
                else BackgroundJobStatus.COMPLETED.value
            )
            return {
                "status": mapped_status,
                "progress_pct": out.progress.completion_pct,
                "current_stage": out.progress.current_stage,
                "error": "; ".join(out.errors) if out.errors else None,
                "metadata_updates": {
                    "dataset_name": out.progress.dataset_name,
                    "accepted_count": out.progress.accepted_count,
                    "rejected_count": out.progress.rejected_count,
                },
            }

        queue_info: BackgroundJobInfo = self.job_manager.submit(
            "generation",
            _worker,
            job_id=resolved_job_id,
            metadata={"raw_prompt": prompt, "dataset_name": dataset_name},
        )
        return {
            "execution_mode": "async",
            "job_id": queue_info.job_id,
            "status": queue_info.status.value,
            "queue_info": queue_info.model_dump(mode="json"),
        }

    def get_status(self, job_id: str) -> dict[str, Any]:
        """Retrieve real progress from agent disk checkpoints and background queue."""
        agent = DatasetGenerationAgent(self.settings)
        agent_snap: AgentProgressSnapshot | None = None
        try:
            agent_snap = agent.get_job_status(job_id)
        except NotFoundError:
            agent_snap = None

        queue_info: BackgroundJobInfo | None = None
        if self.job_manager is not None:
            try:
                queue_info = self.job_manager.get_job(job_id)
            except NotFoundError:
                queue_info = None

        if agent_snap is None and queue_info is None:
            raise NotFoundError(f"Generation job '{job_id}' not found.", details={"job_id": job_id})

        if agent_snap is not None:
            payload = agent_snap.model_dump(mode="json")
            if queue_info is not None and queue_info.cancel_requested and payload["status"] == "RUNNING":
                payload["status"] = BackgroundJobStatus.CANCELLING.value
            if queue_info is not None and queue_info.status == BackgroundJobStatus.FAILED:
                payload["status"] = JobStatus.FAILED.value
                if queue_info.error and queue_info.error not in payload["errors"]:
                    payload["errors"].append(queue_info.error)
            return payload

        assert queue_info is not None
        return {
            "job_id": queue_info.job_id,
            "dataset_name": queue_info.metadata.get("dataset_name") or queue_info.job_id,
            "status": queue_info.status.value,
            "current_stage": queue_info.current_stage,
            "raw_prompt": queue_info.metadata.get("raw_prompt", ""),
            "total_requested": 0,
            "scenarios_generated": 0,
            "attempted_count": 0,
            "accepted_count": 0,
            "rejected_count": 0,
            "total_retries": 0,
            "completion_pct": queue_info.progress_pct,
            "clarification_questions": [],
            "errors": [queue_info.error] if queue_info.error else [],
            "updated_at_utc": queue_info.created_at_utc.isoformat(),
        }

    def list_jobs(self) -> list[dict[str, Any]]:
        """List persisted and queued generation jobs cleanly."""
        agent_jobs = {j.job_id: j.model_dump(mode="json") for j in DatasetGenerationAgent(self.settings).list_jobs()}
        if self.job_manager is not None:
            for qj in self.job_manager.list_jobs(job_type="generation"):
                if qj.job_id in agent_jobs:
                    entry = agent_jobs[qj.job_id]
                    if qj.cancel_requested and entry.get("status") == "RUNNING":
                        entry["status"] = BackgroundJobStatus.CANCELLING.value
                    if qj.status == BackgroundJobStatus.FAILED:
                        entry["status"] = JobStatus.FAILED.value
                        if qj.error and qj.error not in entry.get("errors", []):
                            entry.setdefault("errors", []).append(qj.error)
                else:
                    agent_jobs[qj.job_id] = {
                        "job_id": qj.job_id,
                        "dataset_name": qj.metadata.get("dataset_name") or qj.job_id,
                        "status": qj.status.value,
                        "current_stage": qj.current_stage,
                        "raw_prompt": qj.metadata.get("raw_prompt", ""),
                        "total_requested": 0,
                        "scenarios_generated": 0,
                        "attempted_count": 0,
                        "accepted_count": 0,
                        "rejected_count": 0,
                        "total_retries": 0,
                        "completion_pct": qj.progress_pct,
                        "clarification_questions": [],
                        "errors": [qj.error] if qj.error else [],
                        "updated_at_utc": qj.created_at_utc.isoformat(),
                    }
        return sorted(agent_jobs.values(), key=lambda x: str(x.get("updated_at_utc", "")), reverse=True)

    def get_report(self, job_id: str) -> DatasetGenerationReport:
        """Retrieve final or safely cancelled DatasetGenerationReport."""
        return DatasetGenerationAgent(self.settings).get_job_report(job_id)

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        """Safely request cancellation on both queue worker and persisted checkpoint."""
        queue_cancelled = False
        if self.job_manager is not None:
            try:
                self.job_manager.request_cancel(job_id)
                queue_cancelled = True
            except (NotFoundError, ConflictError):
                pass

        try:
            snap = DatasetGenerationAgent(self.settings).cancel_job(job_id)
            return snap.model_dump(mode="json")
        except NotFoundError:
            if queue_cancelled:
                return self.get_status(job_id)
            raise
