"""API endpoints for the Phase 4 AI Synthetic Dataset Generation Agent."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.agents import (
    AgentExecutionOutput,
    AgentProgressSnapshot,
    DatasetGenerationAgent,
    DatasetGenerationReport,
)
from src.api.dependencies import get_app_settings, get_db_session
from src.core.config import AppSettings

router = APIRouter(prefix="/api/v1/agent", tags=["AI Dataset Generation Agent"])


class AgentRunApiRequest(BaseModel):
    """HTTP payload to submit a natural-language dataset generation request."""

    prompt: str = Field(min_length=1)
    job_id: str | None = None
    clarifications: dict[str, Any] | str | None = None
    dataset_name: str | None = None
    adapter: Literal["auto", "python", "matlab"] | None = None
    max_retries: int = Field(default=2, ge=0, le=10)
    chunk_size: int = Field(default=25, ge=1, le=500)
    max_chunks_per_run: int | None = Field(default=None, ge=1)
    persist_to_db: bool = True


class AgentResumeApiRequest(BaseModel):
    """HTTP payload to resume an AWAITING_INPUT or PAUSED dataset generation job."""

    clarifications: dict[str, Any] | str | None = None
    max_chunks_per_run: int | None = Field(default=None, ge=1)
    persist_to_db: bool = True


@router.post(
    "/jobs",
    response_model=AgentExecutionOutput,
    status_code=status.HTTP_200_OK,
    summary="Submit Natural-Language Dataset Generation Job",
)
def run_agent_job(
    payload: AgentRunApiRequest,
    settings: AppSettings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
) -> AgentExecutionOutput:
    """Execute or initiate a natural-language synthetic dataset generation job."""
    agent = DatasetGenerationAgent(settings)
    return agent.run(
        payload.prompt,
        job_id=payload.job_id,
        clarifications=payload.clarifications,
        dataset_name=payload.dataset_name,
        adapter=payload.adapter,
        max_retries=payload.max_retries,
        chunk_size=payload.chunk_size,
        max_chunks_per_run=payload.max_chunks_per_run,
        persist_to_db=payload.persist_to_db,
        db_session=session if payload.persist_to_db else None,
    )


@router.post(
    "/jobs/{job_id}/resume",
    response_model=AgentExecutionOutput,
    status_code=status.HTTP_200_OK,
    summary="Resume Dataset Generation Job",
)
def resume_agent_job(
    job_id: str,
    payload: AgentResumeApiRequest,
    settings: AppSettings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
) -> AgentExecutionOutput:
    """Resume an AWAITING_INPUT or PAUSED dataset generation job from its saved checkpoint."""
    agent = DatasetGenerationAgent(settings)
    return agent.resume(
        job_id,
        clarifications=payload.clarifications,
        max_chunks_per_run=payload.max_chunks_per_run,
        db_session=session if payload.persist_to_db else None,
    )


@router.get(
    "/jobs",
    response_model=list[AgentProgressSnapshot],
    summary="List Dataset Generation Jobs",
)
def list_agent_jobs(
    settings: AppSettings = Depends(get_app_settings),
) -> list[AgentProgressSnapshot]:
    """List all persisted agent dataset generation jobs."""
    return DatasetGenerationAgent(settings).list_jobs()


@router.get(
    "/jobs/{job_id}",
    response_model=AgentProgressSnapshot,
    summary="Get Dataset Generation Job Progress",
)
def get_agent_job_status(
    job_id: str,
    settings: AppSettings = Depends(get_app_settings),
) -> AgentProgressSnapshot:
    """Fetch current progress snapshot for a specific agent job ID."""
    return DatasetGenerationAgent(settings).get_job_status(job_id)


@router.get(
    "/jobs/{job_id}/report",
    response_model=DatasetGenerationReport,
    summary="Get Dataset Generation Report",
)
def get_agent_job_report(
    job_id: str,
    settings: AppSettings = Depends(get_app_settings),
) -> DatasetGenerationReport:
    """Fetch persisted generation report for a specific job ID."""
    return DatasetGenerationAgent(settings).get_job_report(job_id)


@router.post(
    "/jobs/{job_id}/cancel",
    response_model=AgentProgressSnapshot,
    summary="Cancel Dataset Generation Job Safely",
)
def cancel_agent_job(
    job_id: str,
    settings: AppSettings = Depends(get_app_settings),
) -> AgentProgressSnapshot:
    """Safely cancel an active or paused generation job."""
    return DatasetGenerationAgent(settings).cancel_job(job_id)
