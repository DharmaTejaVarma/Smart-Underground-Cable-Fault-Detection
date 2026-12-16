"""API endpoints for Phase 3 synthetic fault scenario generation."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field, ValidationError

from src.api.dependencies import get_app_settings
from src.core.config import AppSettings
from src.core.exceptions import DomainValidationError
from src.dataset import (
    BatchScenarioConfig,
    BatchSimulationExecutionReport,
    BatchSummary,
    SavedBatchArtifacts,
    ScenarioBatchGenerator,
)
from src.simulation.base import OperatingClass

router = APIRouter(prefix="/api/v1/scenarios", tags=["Synthetic Scenario Generator"])


class ScenarioBatchGenerateApiRequest(BaseModel):
    """HTTP payload for generating a reproducible batch of fault scenarios."""

    batch_name: str = Field(default="api_fault_scenarios", min_length=1, max_length=120)
    total_samples: int = Field(default=120, ge=1, le=50000)
    random_seed: int | None = Field(default=None, ge=0)
    class_distribution_mode: Literal["balanced", "weights", "counts"] = "balanced"
    class_weights: dict[OperatingClass, float] | None = None
    class_counts: dict[OperatingClass, int] | None = None
    enable_cable_variation: bool = False
    cable_variation_pct: float | None = Field(default=None, ge=0.0, le=0.5)
    fault_location_km_range: tuple[float, float] = (0.0, 10.0)
    save_artifacts: bool = True
    simulate_preview_count: int = Field(default=0, ge=0, le=12)


class ScenarioBatchGenerateApiResponse(BaseModel):
    """HTTP response summarizing generated scenarios and optional simulation check."""

    summary: BatchSummary
    artifacts: SavedBatchArtifacts | None = None
    simulation_report: BatchSimulationExecutionReport | None = None


@router.post(
    "/generate",
    response_model=ScenarioBatchGenerateApiResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate Synthetic Fault Scenario Batch",
)
def generate_scenario_batch(
    payload: ScenarioBatchGenerateApiRequest,
    settings: AppSettings = Depends(get_app_settings),
) -> ScenarioBatchGenerateApiResponse:
    """Generate validated scenario configurations and optionally execute preview simulations."""
    try:
        batch_cfg = BatchScenarioConfig.from_app_settings(
            settings,
            batch_name=payload.batch_name,
            total_samples=payload.total_samples,
            random_seed=payload.random_seed,
            class_distribution_mode=payload.class_distribution_mode,
            class_weights=payload.class_weights,
            class_counts=payload.class_counts,
            enable_cable_variation=payload.enable_cable_variation,
            cable_variation_pct=payload.cable_variation_pct,
            fault_location_km_range=payload.fault_location_km_range,
        )
    except ValidationError as exc:
        raise DomainValidationError(
            "Invalid scenario batch configuration.",
            details=exc.errors(),
        ) from exc
    generator = ScenarioBatchGenerator(settings)
    batch = generator.generate(batch_cfg)
    artifacts = generator.save_batch(batch) if payload.save_artifacts else None

    sim_report: BatchSimulationExecutionReport | None = None
    if payload.simulate_preview_count > 0:
        _, sim_report = generator.execute_simulations(
            batch,
            limit=payload.simulate_preview_count,
            save_sim_configs=False,
        )

    return ScenarioBatchGenerateApiResponse(
        summary=batch.summary,
        artifacts=artifacts,
        simulation_report=sim_report,
    )
