"""Typed workflow state, job statuses, parsed request, and progress/report models."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

from src.dataset.batch_generator import BatchScenarioConfig
from src.simulation.base import OperatingClass


class JobStatus(str, Enum):
    """Lifecycle states for an agent dataset generation job."""

    PENDING = "PENDING"
    PARSING = "PARSING"
    AWAITING_INPUT = "AWAITING_INPUT"
    PLANNED = "PLANNED"
    VALIDATED = "VALIDATED"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    COMPLETED_WITH_WARNINGS = "COMPLETED_WITH_WARNINGS"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"


class ParsedDatasetRequest(BaseModel):
    """Structured interpretation extracted from a natural-language user request."""

    raw_prompt: str
    total_samples: int | None = Field(default=None, ge=1)
    operating_classes: list[OperatingClass] = Field(default_factory=list)
    class_distribution_mode: Literal["balanced", "weights", "counts"] = "balanced"
    class_weights: dict[OperatingClass, float] | None = None
    class_counts: dict[OperatingClass, int] | None = None
    fault_location_km_range: tuple[float, float] | None = None
    fault_resistance_ohm_range: tuple[float, float] | None = None
    high_r_resistance_ohm_range: tuple[float, float] | None = None
    inception_angle_deg_range: tuple[float, float] | None = None
    load_power_mw_range: tuple[float, float] | None = None
    load_power_factor_range: tuple[float, float] | None = None
    vary_distances: bool = True
    vary_resistances: bool = True
    vary_loading: bool = True
    vary_inception_angle: bool = True
    vary_cable_parameters: bool = False
    cable_variation_pct: float | None = Field(default=None, ge=0.0, le=0.5)
    cable_length_km: float | None = Field(default=None, gt=0)
    rated_voltage_kv: float | None = Field(default=None, gt=0)
    sampling_rate_hz: float | None = Field(default=None, gt=0)
    duration_sec: float | None = Field(default=None, gt=0)
    random_seed: int | None = Field(default=None, ge=0)
    adapter: Literal["auto", "python", "matlab"] | None = None
    output_format: Literal["npz", "parquet", "csv"] = "npz"
    dataset_name: str | None = None
    missing_essential_fields: list[str] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)
    extraction_notes: list[str] = Field(default_factory=list)


class ExecutionPlanStep(BaseModel):
    """Single step in the planned dataset generation pipeline."""

    step_index: int
    name: str
    tool_name: str
    description: str


class ExecutionPlan(BaseModel):
    """Validated execution plan linking parsed parameters to a BatchScenarioConfig."""

    job_id: str
    can_execute: bool
    needs_clarification: bool = False
    clarification_questions: list[str] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)
    batch_config: BatchScenarioConfig | None = None
    max_retries_per_scenario: int = Field(ge=0, default=2)
    chunk_size: int = Field(ge=1, default=25)
    steps: list[ExecutionPlanStep] = Field(default_factory=list)


class SimulationAttemptRecord(BaseModel):
    """Audit record for executing and validating a single scenario."""

    scenario_id: str
    scenario_index: int
    operating_class: str
    attempts: int = Field(ge=0)
    accepted: bool
    status: Literal["ACCEPTED", "REJECTED"]
    backend_name: str | None = None
    waveform_shape: list[int] | None = None
    failure_reasons: list[str] = Field(default_factory=list)


class AgentProgressSnapshot(BaseModel):
    """Resumable job progress summary persisted on disk."""

    job_id: str
    dataset_name: str
    status: JobStatus
    current_stage: str
    raw_prompt: str
    total_requested: int
    scenarios_generated: int
    attempted_count: int
    accepted_count: int
    rejected_count: int
    total_retries: int
    completion_pct: float
    clarification_questions: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    updated_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class DatasetGenerationReport(BaseModel):
    """Comprehensive execution, validation, and rejection summary report."""

    job_id: str
    dataset_name: str
    status: JobStatus
    raw_prompt: str
    total_requested: int
    scenarios_generated: int
    total_attempted: int
    accepted_count: int
    rejected_count: int
    total_retries: int
    accepted_class_distribution: dict[str, int]
    rejected_samples: list[dict[str, Any]]
    saved_dataset_paths: dict[str, Any] | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    started_at_utc: datetime
    completed_at_utc: datetime
    duration_sec: float


class AgentWorkflowState(TypedDict, total=False):
    """Mutable state dictionary threaded across LangGraph workflow nodes."""

    job_id: str
    raw_prompt: str
    clarifications: dict[str, Any] | str | None
    dataset_name: str
    adapter: Literal["auto", "python", "matlab"] | None
    max_retries: int
    chunk_size: int
    max_chunks_per_run: int | None
    chunks_executed_this_run: int
    cancel_requested: bool
    persist_to_db: bool
    started_at_utc: str
    status: str
    current_stage: str
    parsed_request: dict[str, Any]
    plan: dict[str, Any]
    batch_config: dict[str, Any]
    batch_id: str
    scenarios_json_path: str
    total_scenarios: int
    processed_indices: list[int]
    accepted_records: list[dict[str, Any]]
    rejected_records: list[dict[str, Any]]
    total_retries: int
    saved_dataset_paths: dict[str, Any] | None
    report: dict[str, Any] | None
    clarification_questions: list[str]
    errors: list[str]
    warnings: list[str]
    event_log: list[str]
