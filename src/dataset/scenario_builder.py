"""Scenario configuration builder linking sampled parameters and ground-truth labels."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from src.core.exceptions import DomainValidationError
from src.dataset.labeling import PhaseLiteral, ScenarioLabel, assign_scenario_label
from src.dataset.parameter_sampler import ParameterSamplingConfig, SampledScenarioParameters
from src.simulation.base import (
    CableParameters,
    OperatingClass,
    SimulationRequest,
    SourceLoadParameters,
)


class SimulationSettingsSnapshot(BaseModel):
    """Solver and signal-capture settings carried by a generated scenario."""

    sampling_rate_hz: float = Field(gt=0, default=50000.0)
    duration_sec: float = Field(gt=0, default=0.2)
    pre_fault_duration_sec: float = Field(ge=0, default=0.04)
    num_pi_sections: int = Field(ge=4, le=200, default=20)
    measurement_end: Literal["sending", "receiving"] = "sending"
    high_r_nonlinear_arc: bool = True
    standard_resistance_range_ohm: tuple[float, float] = (0.1, 100.0)
    high_r_resistance_range_ohm: tuple[float, float] = (100.0, 1000.0)

    @model_validator(mode="after")
    def validate_timing(self) -> SimulationSettingsSnapshot:
        if self.pre_fault_duration_sec >= self.duration_sec:
            raise ValueError("pre_fault_duration_sec must be < duration_sec.")
        return self


class FaultScenario(BaseModel):
    """Structured simulation scenario configuration (without fabricated waveforms)."""

    scenario_id: str = Field(min_length=1, max_length=64)
    scenario_index: int = Field(ge=0)
    seed: int = Field(ge=0)
    reproducibility_hash: str = Field(min_length=16)
    label: ScenarioLabel
    inception_angle_deg: float = Field(ge=0.0, le=360.0)
    cable_parameters: CableParameters
    source_load_parameters: SourceLoadParameters
    simulation_settings: SimulationSettingsSnapshot

    @model_validator(mode="after")
    def validate_scenario_consistency(self) -> FaultScenario:
        op = self.label.operating_class
        if op == OperatingClass.HEALTHY:
            if self.label.fault_location_km is not None:
                raise ValueError("HEALTHY scenario must have null fault_location_km.")
            if self.label.fault_resistance_ohm is not None:
                raise ValueError("HEALTHY scenario must have null fault_resistance_ohm.")
            return self

        assert self.label.fault_location_km is not None
        assert self.label.fault_resistance_ohm is not None

        if not (0.0 < self.label.fault_location_km < self.cable_parameters.length_km):
            raise ValueError(
                f"fault_location_km ({self.label.fault_location_km}) exceeds cable length "
                f"({self.cable_parameters.length_km} km)."
            )

        if op == OperatingClass.HIGH_R:
            r_min, r_max = self.simulation_settings.high_r_resistance_range_ohm
        else:
            r_min, r_max = self.simulation_settings.standard_resistance_range_ohm
        if not (r_min <= self.label.fault_resistance_ohm <= r_max):
            raise ValueError(
                f"fault_resistance_ohm ({self.label.fault_resistance_ohm}) for {op.value} "
                f"is outside configured limits [{r_min}, {r_max}]."
            )

        return self

    def to_simulation_request(self) -> SimulationRequest:
        """Convert this scenario configuration into a Phase 2 SimulationRequest."""
        op = self.label.operating_class
        is_healthy = op == OperatingClass.HEALTHY
        internal_loc = (
            round(self.cable_parameters.length_km / 2.0, 4)
            if is_healthy
            else float(self.label.fault_location_km)  # type: ignore[arg-type]
        )
        return SimulationRequest(
            simulation_id=self.scenario_id,
            operating_class=op,
            fault_phases=self.label.fault_phases,
            fault_location_km=internal_loc,
            fault_resistance_ohm=None if is_healthy else self.label.fault_resistance_ohm,
            ground_resistance_ohm=self.label.ground_resistance_ohm,
            inception_angle_deg=self.inception_angle_deg,
            sampling_rate_hz=self.simulation_settings.sampling_rate_hz,
            duration_sec=self.simulation_settings.duration_sec,
            pre_fault_duration_sec=self.simulation_settings.pre_fault_duration_sec,
            num_pi_sections=self.simulation_settings.num_pi_sections,
            measurement_end=self.simulation_settings.measurement_end,
            high_r_nonlinear_arc=self.simulation_settings.high_r_nonlinear_arc,
            enforce_resistance_bounds=True,
            standard_resistance_range_ohm=self.simulation_settings.standard_resistance_range_ohm,
            high_r_resistance_range_ohm=self.simulation_settings.high_r_resistance_range_ohm,
            cable=self.cable_parameters,
            source_load=self.source_load_parameters,
        )

    def to_flat_record(self) -> dict[str, Any]:
        """Flatten scenario configuration and ground-truth labels for tabular manifests."""
        return {
            "scenario_id": self.scenario_id,
            "scenario_index": self.scenario_index,
            "seed": self.seed,
            "reproducibility_hash": self.reproducibility_hash,
            "operating_class": self.label.operating_class.value,
            "class_index": self.label.class_index,
            "is_faulted": self.label.is_faulted,
            "fault_subtype": self.label.fault_subtype,
            "fault_phases": ",".join(self.label.fault_phases),
            "fault_location_km": self.label.fault_location_km,
            "normalized_fault_location": self.label.normalized_fault_location,
            "fault_resistance_ohm": self.label.fault_resistance_ohm,
            "ground_resistance_ohm": self.label.ground_resistance_ohm,
            "inception_angle_deg": self.inception_angle_deg,
            "load_power_mw": self.source_load_parameters.load_power_mw,
            "load_power_factor": self.source_load_parameters.load_power_factor,
            "source_resistance_ohm": self.source_load_parameters.source_resistance_ohm,
            "source_inductance_mh": self.source_load_parameters.source_inductance_mh,
            "cable_type": self.cable_parameters.cable_type,
            "cable_length_km": self.cable_parameters.length_km,
            "rated_voltage_kv": self.cable_parameters.rated_voltage_kv,
            "nominal_frequency_hz": self.cable_parameters.nominal_frequency_hz,
            "resistance_ohm_per_km": self.cable_parameters.resistance_ohm_per_km,
            "inductance_mh_per_km": self.cable_parameters.inductance_mh_per_km,
            "capacitance_uf_per_km": self.cable_parameters.capacitance_uf_per_km,
            "conductance_s_per_km": self.cable_parameters.conductance_s_per_km,
            "sampling_rate_hz": self.simulation_settings.sampling_rate_hz,
            "duration_sec": self.simulation_settings.duration_sec,
            "measurement_end": self.simulation_settings.measurement_end,
        }


def compute_scenario_hash(payload: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hash over scenario configuration parameters."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ScenarioBuilder:
    """Validates and constructs reproducible FaultScenario configurations."""

    def __init__(self, sampling_config: ParameterSamplingConfig | None = None) -> None:
        self.sampling_config = sampling_config or ParameterSamplingConfig()

    def build_from_sampled(
        self,
        sampled: SampledScenarioParameters,
        *,
        scenario_index: int,
        seed: int,
        scenario_id: str | None = None,
    ) -> FaultScenario:
        """Build and validate a FaultScenario from SampledScenarioParameters."""
        return self.build(
            operating_class=sampled.operating_class,
            fault_phases=sampled.fault_phases,
            fault_location_km=sampled.fault_location_km,
            fault_resistance_ohm=sampled.fault_resistance_ohm,
            ground_resistance_ohm=sampled.ground_resistance_ohm,
            inception_angle_deg=sampled.inception_angle_deg,
            cable_parameters=sampled.cable_parameters,
            source_load_parameters=sampled.source_load_parameters,
            scenario_index=scenario_index,
            seed=seed,
            scenario_id=scenario_id,
        )

    def build(
        self,
        *,
        operating_class: OperatingClass,
        fault_phases: tuple[PhaseLiteral, ...] = (),
        fault_location_km: float | None = None,
        fault_resistance_ohm: float | None = None,
        ground_resistance_ohm: float | None = None,
        inception_angle_deg: float = 0.0,
        cable_parameters: CableParameters | None = None,
        source_load_parameters: SourceLoadParameters | None = None,
        scenario_index: int = 0,
        seed: int = 42,
        scenario_id: str | None = None,
    ) -> FaultScenario:
        """Construct, label, and strictly validate a single FaultScenario configuration."""
        cable = cable_parameters or self.sampling_config.base_cable.model_copy(deep=True)
        source_load = source_load_parameters or self.sampling_config.base_source_load.model_copy(
            deep=True
        )
        sim_snapshot = SimulationSettingsSnapshot(
            sampling_rate_hz=self.sampling_config.sampling_rate_hz,
            duration_sec=self.sampling_config.duration_sec,
            pre_fault_duration_sec=self.sampling_config.pre_fault_duration_sec,
            num_pi_sections=self.sampling_config.num_pi_sections,
            measurement_end=self.sampling_config.measurement_end,
            high_r_nonlinear_arc=self.sampling_config.high_r_nonlinear_arc,
            standard_resistance_range_ohm=self.sampling_config.fault_resistance_ohm_range,
            high_r_resistance_range_ohm=self.sampling_config.high_r_resistance_ohm_range,
        )

        label = assign_scenario_label(
            operating_class=operating_class,
            cable_length_km=cable.length_km,
            fault_phases=fault_phases,
            fault_location_km=fault_location_km,
            fault_resistance_ohm=fault_resistance_ohm,
            ground_resistance_ohm=ground_resistance_ohm,
        )

        hash_input = {
            "seed": seed,
            "scenario_index": scenario_index,
            "label": label.model_dump(mode="json"),
            "inception_angle_deg": inception_angle_deg,
            "cable_parameters": cable.model_dump(mode="json"),
            "source_load_parameters": source_load.model_dump(mode="json"),
            "simulation_settings": sim_snapshot.model_dump(mode="json"),
        }
        repro_hash = compute_scenario_hash(hash_input)
        resolved_id = scenario_id or f"scn-{seed}-{scenario_index:06d}-{repro_hash[:8]}"

        try:
            return FaultScenario(
                scenario_id=resolved_id,
                scenario_index=scenario_index,
                seed=seed,
                reproducibility_hash=repro_hash,
                label=label,
                inception_angle_deg=inception_angle_deg,
                cable_parameters=cable,
                source_load_parameters=source_load,
                simulation_settings=sim_snapshot,
            )
        except ValidationError as exc:
            first_msg = exc.errors()[0]["msg"] if exc.errors() else str(exc)
            raise DomainValidationError(
                f"Invalid scenario configuration parameters: {first_msg}",
                details=exc.errors(),
            ) from exc
