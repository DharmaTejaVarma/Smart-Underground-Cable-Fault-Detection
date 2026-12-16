"""Planner converting parsed NL requests into validated execution plans."""

from __future__ import annotations

from pydantic import ValidationError

from src.agents.state import ExecutionPlan, ExecutionPlanStep, ParsedDatasetRequest
from src.core.config import AppSettings, get_settings
from src.dataset.batch_generator import BatchScenarioConfig
from src.dataset.parameter_sampler import ParameterSamplingConfig


def build_default_plan_steps() -> list[ExecutionPlanStep]:
    """Define the deterministic seven-tool pipeline executed by the agent."""
    return [
        ExecutionPlanStep(
            step_index=1,
            name="Validate Configuration",
            tool_name="validate_configuration",
            description="Validate sample counts, class distribution, and physical cable/fault bounds.",
        ),
        ExecutionPlanStep(
            step_index=2,
            name="Generate Fault Scenarios",
            tool_name="generate_scenarios",
            description="Create unique, reproducible fault/healthy scenario configurations and labels.",
        ),
        ExecutionPlanStep(
            step_index=3,
            name="Execute Cable Simulations",
            tool_name="execute_simulation",
            description="Run Phase 2 electrical cable simulation engine across scenario chunks with retries.",
        ),
        ExecutionPlanStep(
            step_index=4,
            name="Validate Waveforms",
            tool_name="validate_waveforms",
            description="Check six-channel dimensions, sampling rate, finite values, and physical bounds.",
        ),
        ExecutionPlanStep(
            step_index=5,
            name="Validate Labels",
            tool_name="validate_labels",
            description="Verify class, phase mask, and null/non-null distance & resistance consistency.",
        ),
        ExecutionPlanStep(
            step_index=6,
            name="Save Accepted Dataset",
            tool_name="save_dataset",
            description="Persist accepted waveforms, labels, and manifest without inventing failed samples.",
        ),
        ExecutionPlanStep(
            step_index=7,
            name="Generate Execution Report",
            tool_name="generate_report",
            description="Summarize accepted counts, class balance, retries, and rejected sample reasons.",
        ),
    ]


class DatasetGenerationPlanner:
    """Translates ParsedDatasetRequest into a validated ExecutionPlan and BatchScenarioConfig."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()

    def create_plan(
        self,
        *,
        job_id: str,
        parsed: ParsedDatasetRequest,
        dataset_name: str | None = None,
        max_retries_per_scenario: int = 2,
        chunk_size: int = 25,
    ) -> ExecutionPlan:
        """Build an ExecutionPlan or flag missing essential configuration for user input."""
        if parsed.missing_essential_fields:
            return ExecutionPlan(
                job_id=job_id,
                can_execute=False,
                needs_clarification=True,
                clarification_questions=list(parsed.clarification_questions),
                max_retries_per_scenario=max_retries_per_scenario,
                chunk_size=chunk_size,
                steps=build_default_plan_steps(),
            )

        assert parsed.total_samples is not None
        try:
            sampling_cfg = ParameterSamplingConfig.from_app_settings(
                self.settings,
                enable_cable_variation=parsed.vary_cable_parameters,
                cable_variation_pct=parsed.cable_variation_pct,
            )

            if parsed.cable_length_km is not None:
                sampling_cfg.base_cable.length_km = parsed.cable_length_km
                sampling_cfg.fault_location_km_range = (0.0, parsed.cable_length_km)
            if parsed.rated_voltage_kv is not None:
                sampling_cfg.base_cable.rated_voltage_kv = parsed.rated_voltage_kv
            if parsed.sampling_rate_hz is not None:
                sampling_cfg.sampling_rate_hz = parsed.sampling_rate_hz
            if parsed.duration_sec is not None:
                sampling_cfg.duration_sec = parsed.duration_sec

            if parsed.fault_location_km_range is not None:
                sampling_cfg.fault_location_km_range = parsed.fault_location_km_range
            if parsed.fault_resistance_ohm_range is not None:
                sampling_cfg.fault_resistance_ohm_range = parsed.fault_resistance_ohm_range
                sampling_cfg.ground_resistance_ohm_range = parsed.fault_resistance_ohm_range
            if parsed.high_r_resistance_ohm_range is not None:
                sampling_cfg.high_r_resistance_ohm_range = parsed.high_r_resistance_ohm_range
            if parsed.inception_angle_deg_range is not None:
                sampling_cfg.inception_angle_deg_range = parsed.inception_angle_deg_range
            if parsed.load_power_mw_range is not None:
                sampling_cfg.load_power_mw_range = parsed.load_power_mw_range
            if parsed.load_power_factor_range is not None:
                sampling_cfg.load_power_factor_range = parsed.load_power_factor_range

            # Re-validate mutated sampling_cfg before wrapping into BatchScenarioConfig.
            validated_sampling = ParameterSamplingConfig.model_validate(sampling_cfg.model_dump())
            resolved_name = parsed.dataset_name or dataset_name or f"dataset_{job_id}"

            batch_cfg = BatchScenarioConfig(
                batch_name=resolved_name,
                total_samples=parsed.total_samples,
                random_seed=(
                    parsed.random_seed
                    if parsed.random_seed is not None
                    else self.settings.simulation.random_seed
                ),
                class_distribution_mode=parsed.class_distribution_mode,
                class_weights=parsed.class_weights,
                class_counts=parsed.class_counts,
                allowed_classes=tuple(parsed.operating_classes),
                shuffle=True,
                sampling_config=validated_sampling,
            )
            return ExecutionPlan(
                job_id=job_id,
                can_execute=True,
                needs_clarification=False,
                batch_config=batch_cfg,
                max_retries_per_scenario=max_retries_per_scenario,
                chunk_size=chunk_size,
                steps=build_default_plan_steps(),
            )
        except ValidationError as exc:
            errors = [err.get("msg", str(err)) for err in exc.errors()]
            return ExecutionPlan(
                job_id=job_id,
                can_execute=False,
                needs_clarification=False,
                validation_errors=errors,
                max_retries_per_scenario=max_retries_per_scenario,
                chunk_size=chunk_size,
                steps=build_default_plan_steps(),
            )
