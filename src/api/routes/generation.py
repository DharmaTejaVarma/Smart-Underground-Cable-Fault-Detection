"""Generation API endpoints supporting async queue execution, status, reports, and safe cancellation."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session, sessionmaker

from src.agents import (
    AgentExecutionOutput,
    DatasetGenerationAgent,
    DatasetGenerationReport,
)
from src.api.dependencies import (
    get_app_settings,
    get_db_session,
    get_job_manager,
    get_session_factory,
)
from src.core.config import AppSettings
from src.services import BackgroundJobManager, GenerationService

router = APIRouter(prefix="/api/v1/generation", tags=["Generation Jobs"])


class GenerationCreateRequest(BaseModel):
    """HTTP payload to create a synthetic dataset generation job."""

    prompt: str = Field(min_length=1)
    job_id: str | None = None
    clarifications: dict[str, Any] | str | None = None
    dataset_name: str | None = None
    adapter: Literal["auto", "python", "matlab"] | None = None
    max_retries: int = Field(default=2, ge=0, le=10)
    chunk_size: int = Field(default=25, ge=1, le=500)
    max_chunks_per_run: int | None = Field(default=None, ge=1)
    persist_to_db: bool = True
    run_async: bool = True


class GenerationResumeRequest(BaseModel):
    """HTTP payload to resume an AWAITING_INPUT or PAUSED dataset generation job."""

    clarifications: dict[str, Any] | str | None = None
    max_chunks_per_run: int | None = Field(default=None, ge=1)
    persist_to_db: bool = True


@router.post(
    "/jobs",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Create Dataset Generation Job",
)
def create_generation_job(
    payload: GenerationCreateRequest,
    settings: AppSettings = Depends(get_app_settings),
    job_manager: BackgroundJobManager = Depends(get_job_manager),
    session_factory: sessionmaker[Session] = Depends(get_session_factory),
) -> dict[str, Any]:
    """Create a dataset generation job (queued asynchronously or executed synchronously)."""
    svc = GenerationService(
        settings, job_manager=job_manager, session_factory=session_factory
    )
    return svc.create_job(
        prompt=payload.prompt,
        job_id=payload.job_id,
        clarifications=payload.clarifications,
        dataset_name=payload.dataset_name,
        adapter=payload.adapter,
        max_retries=payload.max_retries,
        chunk_size=payload.chunk_size,
        max_chunks_per_run=payload.max_chunks_per_run,
        persist_to_db=payload.persist_to_db,
        run_async=payload.run_async,
    )


@router.get(
    "/jobs",
    summary="List Dataset Generation Jobs",
)
def list_generation_jobs(
    settings: AppSettings = Depends(get_app_settings),
    job_manager: BackgroundJobManager = Depends(get_job_manager),
) -> list[dict[str, Any]]:
    """List persisted and queued dataset generation jobs."""
    return GenerationService(settings, job_manager=job_manager).list_jobs()


@router.get(
    "/jobs/{job_id}",
    summary="Retrieve Generation Job Status",
)
def get_generation_job_status(
    job_id: str,
    settings: AppSettings = Depends(get_app_settings),
    job_manager: BackgroundJobManager = Depends(get_job_manager),
) -> dict[str, Any]:
    """Retrieve live progress snapshot and honest lifecycle state for ``job_id``."""
    return GenerationService(settings, job_manager=job_manager).get_status(job_id)


@router.get(
    "/jobs/{job_id}/report",
    response_model=DatasetGenerationReport,
    summary="Retrieve Generation Report",
)
def get_generation_job_report(
    job_id: str,
    settings: AppSettings = Depends(get_app_settings),
    job_manager: BackgroundJobManager = Depends(get_job_manager),
) -> DatasetGenerationReport:
    """Retrieve completed or safely cancelled generation summary report."""
    return GenerationService(settings, job_manager=job_manager).get_report(job_id)


@router.post(
    "/jobs/{job_id}/cancel",
    status_code=status.HTTP_200_OK,
    summary="Safely Cancel Generation Job",
)
def cancel_generation_job(
    job_id: str,
    settings: AppSettings = Depends(get_app_settings),
    job_manager: BackgroundJobManager = Depends(get_job_manager),
) -> dict[str, Any]:
    """Safely cancel an active or paused generation job at the next scenario boundary."""
    return GenerationService(settings, job_manager=job_manager).cancel_job(job_id)


@router.post(
    "/jobs/{job_id}/resume",
    response_model=AgentExecutionOutput,
    summary="Resume Paused or Clarification-Awaiting Generation Job",
)
def resume_generation_job(
    job_id: str,
    payload: GenerationResumeRequest,
    settings: AppSettings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
) -> AgentExecutionOutput:
    """Resume generation job after supplying clarifications or next chunk allowance."""
    return DatasetGenerationAgent(settings).resume(
        job_id,
        clarifications=payload.clarifications,
        max_chunks_per_run=payload.max_chunks_per_run,
        db_session=session if payload.persist_to_db else None,
    )
