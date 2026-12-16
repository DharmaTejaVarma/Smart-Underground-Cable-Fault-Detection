"""Batch fault scenario generation, structured persistence, and simulation execution."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator
from sqlalchemy.orm import Session

from src.core.config import AppSettings, get_settings
from src.core.exceptions import DomainValidationError
from src.core.logging import get_logger
from src.dataset.labeling import OPERATING_CLASS_ORDER
from src.dataset.parameter_sampler import (
    ParameterSampler,
    ParameterSamplingConfig,
    allocate_class_counts,
)
from src.dataset.scenario_builder import FaultScenario, ScenarioBuilder
from src.simulation.base import OperatingClass, SimulationResult
from src.simulation.runner import SimulationService

if TYPE_CHECKING:
    pass

logger = get_logger("dataset.batch_generator")


class BatchScenarioConfig(BaseModel):
    """Configuration defining a batch of synthetic fault simulation scenarios."""

    batch_name: str = Field(min_length=1, max_length=120, default="synthetic_fault_scenarios")
    total_samples: int = Field(ge=1, default=120)
    random_seed: int = Field(ge=0, default=42)
    class_distribution_mode: Literal["balanced", "weights", "counts"] = "balanced"
    class_weights: dict[OperatingClass, float] | None = None
    class_counts: dict[OperatingClass, int] | None = None
    allowed_classes: tuple[OperatingClass, ...] = OPERATING_CLASS_ORDER
    shuffle: bool = True
    sampling_config: ParameterSamplingConfig = Field(default_factory=ParameterSamplingConfig)

    @model_validator(mode="after")
    def validate_distribution(self) -> BatchScenarioConfig:
        # Validate allocation upfront so bad distribution specs fail immediately.
        allocate_class_counts(
            total_samples=self.total_samples,
            mode=self.class_distribution_mode,
            class_weights=self.class_weights,
            class_counts=self.class_counts,
            allowed_classes=self.allowed_classes,
        )
        return self

    @classmethod
    def from_app_settings(
        cls,
        settings: AppSettings,
        *,
        batch_name: str = "synthetic_fault_scenarios",
        total_samples: int = 120,
        random_seed: int | None = None,
        class_distribution_mode: Literal["balanced", "weights", "counts"] = "balanced",
        class_weights: dict[OperatingClass, float] | None = None,
        class_counts: dict[OperatingClass, int] | None = None,
        enable_cable_variation: bool = False,
        cable_variation_pct: float | None = None,
        fault_location_km_range: tuple[float, float] = (0.0, 10.0),
    ) -> BatchScenarioConfig:
        """Create a BatchScenarioConfig initialized from application config.yaml settings."""
        sampling_cfg = ParameterSamplingConfig.from_app_settings(
            settings,
            enable_cable_variation=enable_cable_variation,
            cable_variation_pct=cable_variation_pct,
            fault_location_km_range=fault_location_km_range,
        )
        return cls(
            batch_name=batch_name,
            total_samples=total_samples,
            random_seed=(
                random_seed if random_seed is not None else settings.simulation.random_seed
            ),
            class_distribution_mode=class_distribution_mode,
            class_weights=class_weights,
            class_counts=class_counts,
            sampling_config=sampling_cfg,
        )


class ParameterRangeStats(BaseModel):
    """Observed min/max/mean range for a numeric scenario parameter."""

    count: int
    min_value: float
    max_value: float
    mean_value: float


class BatchSummary(BaseModel):
    """Summary statistics proving class balance, uniqueness, and parameter coverage."""

    batch_id: str
    batch_name: str
    random_seed: int
    total_scenarios: int
    unique_scenario_ids: int
    unique_parameter_hashes: int
    all_ids_unique: bool
    class_distribution: dict[str, int]
    subtype_distribution: dict[str, int]
    healthy_null_labels_verified: bool
    parameter_ranges: dict[str, ParameterRangeStats]
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SavedBatchArtifacts(BaseModel):
    """Paths to structured files written for a generated scenario batch."""

    output_dir: str
    scenarios_json_path: str
    manifest_csv_path: str
    manifest_parquet_path: str | None
    summary_json_path: str


class BatchSimulationExecutionReport(BaseModel):
    """Execution report when running generated scenarios through the Phase 2 simulation engine."""

    batch_id: str
    total_executed: int
    succeeded: int
    failed: int
    backend_names: list[str]
    failures: list[dict[str, str]]
    sample_results_summary: list[dict[str, Any]]


@dataclass(slots=True)
class GeneratedScenarioBatch:
    """In-memory generated batch of scenario configurations and summary diagnostics."""

    batch_id: str
    config: BatchScenarioConfig
    scenarios: list[FaultScenario]
    summary: BatchSummary

    def to_dataframe(self) -> pd.DataFrame:
        """Convert scenario configurations and labels into a pandas DataFrame."""
        return pd.DataFrame([scenario.to_flat_record() for scenario in self.scenarios])


def _compute_numeric_stats(values: list[float]) -> ParameterRangeStats | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return ParameterRangeStats(
        count=int(len(arr)),
        min_value=float(np.min(arr)),
        max_value=float(np.max(arr)),
        mean_value=float(np.mean(arr)),
    )


class ScenarioBatchGenerator:
    """Generates reproducible batches of fault scenario configs and executes simulations."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()

    def generate(self, config: BatchScenarioConfig) -> GeneratedScenarioBatch:
        """Generate a batch of unique, validated FaultScenario configurations."""
        class_counts = allocate_class_counts(
            total_samples=config.total_samples,
            mode=config.class_distribution_mode,
            class_weights=config.class_weights,
            class_counts=config.class_counts,
            allowed_classes=config.allowed_classes,
        )

        sampler = ParameterSampler(config.sampling_config, seed=config.random_seed)
        builder = ScenarioBuilder(config.sampling_config)

        if config.shuffle:
            schedule = sampler.shuffle_class_schedule(class_counts)
        else:
            schedule = []
            for op_class in config.allowed_classes:
                schedule.extend([op_class] * class_counts.get(op_class, 0))

        scenarios: list[FaultScenario] = []
        seen_ids: set[str] = set()
        seen_hashes: set[str] = set()

        for idx, op_class in enumerate(schedule):
            scenario: FaultScenario | None = None
            for _attempt in range(10):
                sampled = sampler.sample_for_class(op_class)
                candidate = builder.build_from_sampled(
                    sampled,
                    scenario_index=idx,
                    seed=config.random_seed,
                )
                if (
                    candidate.scenario_id not in seen_ids
                    and candidate.reproducibility_hash not in seen_hashes
                ):
                    scenario = candidate
                    break
            if scenario is None:
                raise DomainValidationError(
                    f"Could not produce a unique scenario at index {idx} after retries."
                )

            seen_ids.add(scenario.scenario_id)
            seen_hashes.add(scenario.reproducibility_hash)
            scenarios.append(scenario)

        batch_id = f"batch-{config.random_seed}-{uuid.uuid5(uuid.NAMESPACE_OID, json.dumps([s.scenario_id for s in scenarios])).hex[:10]}"
        summary = self._build_summary(
            batch_id=batch_id,
            config=config,
            scenarios=scenarios,
        )
        logger.info(
            "Generated %d synthetic scenarios (batch_id=%s, seed=%d, classes=%s).",
            len(scenarios),
            batch_id,
            config.random_seed,
            summary.class_distribution,
        )
        return GeneratedScenarioBatch(
            batch_id=batch_id,
            config=config,
            scenarios=scenarios,
            summary=summary,
        )

    @staticmethod
    def _build_summary(
        *,
        batch_id: str,
        config: BatchScenarioConfig,
        scenarios: list[FaultScenario],
    ) -> BatchSummary:
        class_dist: dict[str, int] = {op.value: 0 for op in config.allowed_classes}
        subtype_dist: dict[str, int] = {}
        healthy_ok = True

        fault_distances: list[float] = []
        std_resistances: list[float] = []
        high_r_resistances: list[float] = []
        inception_angles: list[float] = []
        load_mw_vals: list[float] = []
        load_pf_vals: list[float] = []
        cable_r_vals: list[float] = []
        cable_l_vals: list[float] = []
        cable_c_vals: list[float] = []

        for sc in scenarios:
            op = sc.label.operating_class
            class_dist[op.value] = class_dist.get(op.value, 0) + 1
            subtype_dist[sc.label.fault_subtype] = subtype_dist.get(sc.label.fault_subtype, 0) + 1

            if op == OperatingClass.HEALTHY:
                if sc.label.fault_location_km is not None or sc.label.fault_resistance_ohm is not None:
                    healthy_ok = False
            else:
                if sc.label.fault_location_km is not None:
                    fault_distances.append(sc.label.fault_location_km)
                if sc.label.fault_resistance_ohm is not None:
                    if op == OperatingClass.HIGH_R:
                        high_r_resistances.append(sc.label.fault_resistance_ohm)
                    else:
                        std_resistances.append(sc.label.fault_resistance_ohm)

            inception_angles.append(sc.inception_angle_deg)
            load_mw_vals.append(sc.source_load_parameters.load_power_mw)
            load_pf_vals.append(sc.source_load_parameters.load_power_factor)
            cable_r_vals.append(sc.cable_parameters.resistance_ohm_per_km)
            cable_l_vals.append(sc.cable_parameters.inductance_mh_per_km)
            cable_c_vals.append(sc.cable_parameters.capacitance_uf_per_km)

        ranges: dict[str, ParameterRangeStats] = {}
        for key, vals in (
            ("fault_location_km", fault_distances),
            ("fault_resistance_ohm_standard", std_resistances),
            ("fault_resistance_ohm_high_r", high_r_resistances),
            ("inception_angle_deg", inception_angles),
            ("load_power_mw", load_mw_vals),
            ("load_power_factor", load_pf_vals),
            ("cable_resistance_ohm_per_km", cable_r_vals),
            ("cable_inductance_mh_per_km", cable_l_vals),
            ("cable_capacitance_uf_per_km", cable_c_vals),
        ):
            stats = _compute_numeric_stats(vals)
            if stats is not None:
                ranges[key] = stats

        unique_ids = len({s.scenario_id for s in scenarios})
        unique_hashes = len({s.reproducibility_hash for s in scenarios})
        return BatchSummary(
            batch_id=batch_id,
            batch_name=config.batch_name,
            random_seed=config.random_seed,
            total_scenarios=len(scenarios),
            unique_scenario_ids=unique_ids,
            unique_parameter_hashes=unique_hashes,
            all_ids_unique=(unique_ids == len(scenarios)),
            class_distribution=class_dist,
            subtype_distribution=dict(sorted(subtype_dist.items())),
            healthy_null_labels_verified=healthy_ok,
            parameter_ranges=ranges,
        )

    def save_batch(
        self,
        batch: GeneratedScenarioBatch,
        *,
        output_dir: Path | None = None,
        write_parquet: bool = True,
    ) -> SavedBatchArtifacts:
        """Persist generated scenarios in JSON, CSV, and optional Parquet formats."""
        base_dir = output_dir or self.settings.resolve_path(self.settings.dataset.scenarios_dir)
        batch_dir = base_dir / f"{batch.config.batch_name}_{batch.batch_id}"
        batch_dir.mkdir(parents=True, exist_ok=True)

        scenarios_json_path = batch_dir / "scenarios.json"
        payload = {
            "batch_id": batch.batch_id,
            "batch_name": batch.config.batch_name,
            "random_seed": batch.config.random_seed,
            "summary": batch.summary.model_dump(mode="json"),
            "scenarios": [sc.model_dump(mode="json") for sc in batch.scenarios],
        }
        with scenarios_json_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

        df = batch.to_dataframe()
        manifest_csv_path = batch_dir / "scenarios_manifest.csv"
        df.to_csv(manifest_csv_path, index=False)

        manifest_parquet_path: Path | None = None
        if write_parquet:
            try:
                candidate = batch_dir / "scenarios_manifest.parquet"
                df.to_parquet(candidate, index=False)
                manifest_parquet_path = candidate
            except Exception as exc:
                logger.warning("Parquet manifest export skipped (%s).", exc)

        summary_json_path = batch_dir / "batch_summary.json"
        with summary_json_path.open("w", encoding="utf-8") as handle:
            json.dump(batch.summary.model_dump(mode="json"), handle, indent=2)

        logger.info("Saved scenario batch '%s' to %s.", batch.batch_id, batch_dir)
        return SavedBatchArtifacts(
            output_dir=str(batch_dir),
            scenarios_json_path=str(scenarios_json_path),
            manifest_csv_path=str(manifest_csv_path),
            manifest_parquet_path=(
                str(manifest_parquet_path) if manifest_parquet_path is not None else None
            ),
            summary_json_path=str(summary_json_path),
        )

    @staticmethod
    def load_scenarios_json(scenarios_json_path: Path) -> tuple[BatchSummary, list[FaultScenario]]:
        """Reload and validate saved scenario configurations from scenarios.json."""
        with scenarios_json_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        summary = BatchSummary.model_validate(raw["summary"])
        scenarios = [FaultScenario.model_validate(item) for item in raw["scenarios"]]
        return summary, scenarios

    def execute_simulations(
        self,
        batch: GeneratedScenarioBatch,
        *,
        simulation_service: SimulationService | None = None,
        adapter: Literal["auto", "python", "matlab"] | None = None,
        limit: int | None = None,
        indices: list[int] | None = None,
        save_sim_configs: bool = False,
        output_dir: Path | None = None,
        db_session: Session | None = None,
        cable_profile_id: int | None = None,
        continue_on_error: bool = False,
    ) -> tuple[list[tuple[FaultScenario, SimulationResult]], BatchSimulationExecutionReport]:
        """Execute generated scenarios through the Phase 2 electrical simulation engine."""
        service = simulation_service or SimulationService(self.settings)

        if indices is not None:
            selected = [batch.scenarios[i] for i in indices]
        elif limit is not None:
            selected = batch.scenarios[:limit]
        else:
            selected = list(batch.scenarios)

        completed: list[tuple[FaultScenario, SimulationResult]] = []
        failures: list[dict[str, str]] = []
        backends_used: set[str] = set()
        sample_summaries: list[dict[str, Any]] = []

        for scenario in selected:
            sim_request = scenario.to_simulation_request()
            try:
                result, _cfg_path = service.run_simulation(
                    sim_request,
                    adapter=adapter,
                    save_config=save_sim_configs,
                    output_dir=output_dir,
                    db_session=db_session,
                    cable_profile_id=cable_profile_id,
                )
                completed.append((scenario, result))
                backends_used.add(result.metadata.backend_name)
                sample_summaries.append(
                    {
                        "scenario_id": scenario.scenario_id,
                        "operating_class": scenario.label.operating_class.value,
                        "fault_location_km": scenario.label.fault_location_km,
                        "fault_resistance_ohm": scenario.label.fault_resistance_ohm,
                        "num_samples": result.metadata.num_samples,
                        "sampling_rate_hz": result.metadata.sampling_rate_hz,
                        "backend_name": result.metadata.backend_name,
                        "ia_rms_postfault": result.metadata.channel_stats["Ia"].rms_postfault,
                    }
                )
            except Exception as exc:
                if not continue_on_error:
                    raise
                failures.append({"scenario_id": scenario.scenario_id, "error": str(exc)})

        report = BatchSimulationExecutionReport(
            batch_id=batch.batch_id,
            total_executed=len(selected),
            succeeded=len(completed),
            failed=len(failures),
            backend_names=sorted(backends_used),
            failures=failures,
            sample_results_summary=sample_summaries,
        )
        return completed, report
