"""Thread-pool background job queue with persistent status and safe cancellation."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from enum import Enum
import json
from pathlib import Path
import threading
from typing import Any
import uuid

from pydantic import BaseModel, Field

from src.core.exceptions import ConflictError, NotFoundError
from src.core.logging import get_logger

logger = get_logger("services.job_queue")


class BackgroundJobStatus(str, Enum):
    """Lifecycle states tracked honestly by the background job queue."""

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    COMPLETED_WITH_WARNINGS = "COMPLETED_WITH_WARNINGS"
    AWAITING_INPUT = "AWAITING_INPUT"
    CANCELLING = "CANCELLING"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"


TERMINAL_STATUSES = {
    BackgroundJobStatus.COMPLETED,
    BackgroundJobStatus.COMPLETED_WITH_WARNINGS,
    BackgroundJobStatus.CANCELLED,
    BackgroundJobStatus.FAILED,
}


class BackgroundJobInfo(BaseModel):
    """Serialized state snapshot for any long-running backend job."""

    job_id: str
    job_type: str
    status: BackgroundJobStatus
    progress_pct: float = Field(ge=0.0, le=100.0, default=0.0)
    current_stage: str = "queued"
    cancel_requested: bool = False
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    started_at_utc: datetime | None = None
    completed_at_utc: datetime | None = None
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class JobExecutionContext:
    """Execution handle passed to worker callables for progress updates and cancel checks."""

    def __init__(
        self,
        manager: "BackgroundJobManager",
        job_id: str,
        cancel_event: threading.Event,
    ) -> None:
        self._manager = manager
        self.job_id = job_id
        self._cancel_event = cancel_event

    def is_cancelled(self) -> bool:
        """Return True if cooperative cancellation has been requested."""
        return self._cancel_event.is_set()

    def update_progress(
        self,
        *,
        progress_pct: float | None = None,
        current_stage: str | None = None,
        metadata_updates: dict[str, Any] | None = None,
    ) -> None:
        """Atomically persist real progress counters to memory and disk."""
        self._manager._update_job_fields(
            self.job_id,
            progress_pct=progress_pct,
            current_stage=current_stage,
            metadata_updates=metadata_updates,
        )


class BackgroundJobManager:
    """Cooperative background job executor persisting job state across restarts."""

    def __init__(self, state_dir: Path, *, max_workers: int = 2) -> None:
        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="cable-job")
        self._jobs: dict[str, BackgroundJobInfo] = {}
        self._futures: dict[str, Future[Any]] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._load_existing_from_disk()

    def _job_file(self, job_id: str) -> Path:
        return self.state_dir / f"{job_id}.json"

    def _persist(self, info: BackgroundJobInfo) -> None:
        with self._job_file(info.job_id).open("w", encoding="utf-8") as handle:
            json.dump(info.model_dump(mode="json"), handle, indent=2)

    def _load_existing_from_disk(self) -> None:
        for path in sorted(self.state_dir.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                info = BackgroundJobInfo.model_validate(raw)
                self._jobs[info.job_id] = info
            except Exception as exc:
                logger.warning("Ignoring corrupt job state file %s: %s", path, exc)

    def _update_job_fields(
        self,
        job_id: str,
        *,
        status: BackgroundJobStatus | None = None,
        progress_pct: float | None = None,
        current_stage: str | None = None,
        cancel_requested: bool | None = None,
        started_at_utc: datetime | None = None,
        completed_at_utc: datetime | None = None,
        error: str | None = None,
        metadata_updates: dict[str, Any] | None = None,
    ) -> BackgroundJobInfo:
        with self._lock:
            info = self._jobs.get(job_id)
            if info is None:
                raise NotFoundError(f"Background job '{job_id}' not found.")
            updates: dict[str, Any] = {}
            if status is not None:
                updates["status"] = status
            if progress_pct is not None:
                updates["progress_pct"] = round(max(0.0, min(100.0, float(progress_pct))), 2)
            if current_stage is not None:
                updates["current_stage"] = current_stage
            if cancel_requested is not None:
                updates["cancel_requested"] = cancel_requested
            if started_at_utc is not None:
                updates["started_at_utc"] = started_at_utc
            if completed_at_utc is not None:
                updates["completed_at_utc"] = completed_at_utc
            if error is not None:
                updates["error"] = error
            if metadata_updates:
                merged = dict(info.metadata)
                merged.update(metadata_updates)
                updates["metadata"] = merged

            updated = info.model_copy(update=updates)
            self._jobs[job_id] = updated
            self._persist(updated)
            return updated

    def submit(
        self,
        job_type: str,
        worker_fn: Callable[[JobExecutionContext], dict[str, Any]],
        *,
        job_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> BackgroundJobInfo:
        """Enqueue a worker function asynchronously and return its initial QUEUED descriptor."""
        resolved_id = job_id or f"{job_type}-{uuid.uuid4().hex[:10]}"
        cancel_event = threading.Event()
        with self._lock:
            if resolved_id in self._jobs and self._jobs[resolved_id].status not in TERMINAL_STATUSES:
                raise ConflictError(f"Job '{resolved_id}' is already active.")
            info = BackgroundJobInfo(
                job_id=resolved_id,
                job_type=job_type,
                status=BackgroundJobStatus.QUEUED,
                progress_pct=0.0,
                current_stage="queued",
                metadata=dict(metadata or {}),
            )
            self._jobs[resolved_id] = info
            self._cancel_events[resolved_id] = cancel_event
            self._persist(info)

        ctx = JobExecutionContext(self, resolved_id, cancel_event)

        def _runner() -> None:
            if cancel_event.is_set():
                self._update_job_fields(
                    resolved_id,
                    status=BackgroundJobStatus.CANCELLED,
                    current_stage="cancelled_before_start",
                    cancel_requested=True,
                    completed_at_utc=datetime.now(timezone.utc),
                )
                return

            self._update_job_fields(
                resolved_id,
                status=BackgroundJobStatus.RUNNING,
                current_stage="running",
                started_at_utc=datetime.now(timezone.utc),
            )
            try:
                outcome = worker_fn(ctx) or {}
                final_status_raw = outcome.get("status")
                if final_status_raw and final_status_raw in BackgroundJobStatus.__members__:
                    final_status = BackgroundJobStatus(final_status_raw)
                elif cancel_event.is_set():
                    final_status = BackgroundJobStatus.CANCELLED
                else:
                    final_status = BackgroundJobStatus.COMPLETED

                final_pct = outcome.get(
                    "progress_pct",
                    100.0 if final_status in (BackgroundJobStatus.COMPLETED, BackgroundJobStatus.COMPLETED_WITH_WARNINGS) else None,
                )
                self._update_job_fields(
                    resolved_id,
                    status=final_status,
                    progress_pct=final_pct,
                    current_stage=outcome.get("current_stage", final_status.value.lower()),
                    completed_at_utc=(
                        datetime.now(timezone.utc)
                        if final_status in TERMINAL_STATUSES
                        else None
                    ),
                    error=outcome.get("error"),
                    metadata_updates=outcome.get("metadata_updates"),
                )
            except Exception as exc:
                logger.exception("Background job '%s' failed: %s", resolved_id, exc)
                self._update_job_fields(
                    resolved_id,
                    status=BackgroundJobStatus.FAILED,
                    current_stage="failed",
                    completed_at_utc=datetime.now(timezone.utc),
                    error=str(exc),
                )

        future = self._executor.submit(_runner)
        with self._lock:
            self._futures[resolved_id] = future
        return info

    def request_cancel(self, job_id: str) -> BackgroundJobInfo:
        """Signal cooperative cancellation for an active job."""
        with self._lock:
            info = self._jobs.get(job_id)
            if info is None:
                raise NotFoundError(f"Job '{job_id}' not found.")
            if info.status in TERMINAL_STATUSES:
                raise ConflictError(
                    f"Job '{job_id}' is already in terminal state '{info.status.value}'."
                )
            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()
            next_status = (
                BackgroundJobStatus.CANCELLED
                if info.status == BackgroundJobStatus.QUEUED
                else BackgroundJobStatus.CANCELLING
            )
            return self._update_job_fields(
                job_id,
                status=next_status,
                cancel_requested=True,
                current_stage="cancelling",
                completed_at_utc=(
                    datetime.now(timezone.utc)
                    if next_status == BackgroundJobStatus.CANCELLED
                    else None
                ),
            )

    def get_job(self, job_id: str) -> BackgroundJobInfo:
        """Retrieve current status snapshot for a job ID."""
        with self._lock:
            if job_id not in self._jobs:
                raise NotFoundError(f"Job '{job_id}' not found.")
            return self._jobs[job_id]

    def list_jobs(self, *, job_type: str | None = None) -> list[BackgroundJobInfo]:
        """List known jobs sorted newest-first."""
        with self._lock:
            items = list(self._jobs.values())
        if job_type is not None:
            items = [item for item in items if item.job_type == job_type]
        return sorted(items, key=lambda x: x.created_at_utc, reverse=True)

    def wait(self, job_id: str, timeout: float = 120.0) -> BackgroundJobInfo:
        """Block until the specified background future finishes (helpful in tests)."""
        with self._lock:
            fut = self._futures.get(job_id)
        if fut is not None:
            fut.result(timeout=timeout)
        return self.get_job(job_id)

    def shutdown(self, wait: bool = False) -> None:
        """Shutdown background worker pool cleanly."""
        self._executor.shutdown(wait=wait)
