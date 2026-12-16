"""Reproducible random parameter sampling and class count allocation for scenarios."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator

from src.core.exceptions import DomainValidationError
from src.dataset.labeling import (
    FAULT_PHASE_OPTIONS,
    OPERATING_CLASS_ORDER,
    PhaseLiteral,
)
from src.simulation.base import (
    CableParameters,
    OperatingClass,
    SourceLoadParameters,
)

if TYPE_CHECKING:
    from src.core.config import AppSettings


def _validate_bounds(bounds: tuple[float, float], name: str, *, strict_positive: bool = False) -> None:
    low, high = bounds
    if strict_positive and low <= 0.0:
        raise ValueError(f"{name} lower bound ({low}) must be > 0.")
    if low >= high:
        raise ValueError(f"{name} lower bound ({low}) must be < upper bound ({high}).")


class CableVariationConfig(BaseModel):
    """Configurable tolerances for varying cable electrical parameters across scenarios."""

    enabled: bool = False
    resistance_pct_variation: float = Field(ge=0.0, le=0.5, default=0.05)
    inductance_pct_variation: float = Field(ge=0.0, le=0.5, default=0.05)
    capacitance_pct_variation: float = Field(ge=0.0, le=0.5, default=0.05)
    conductance_pct_variation: float = Field(ge=0.0, le=0.5, default=0.05)
    zero_sequence_pct_variation: float = Field(ge=0.0, le=0.5, default=0.05)
    cable_types: tuple[Literal["XLPE", "PILC", "EPR"], ...] | None = None
    length_km_range: tuple[float, float] | None = None

    @model_validator(mode="after")
    def validate_variation_ranges(self) -> CableVariationConfig:
        if self.length_km_range is not None:
            _validate_bounds(self.length_km_range, "length_km_range", strict_positive=True)
        return self


class ParameterSamplingConfig(BaseModel):
    """Bounds and solver options controlling synthetic fault scenario parameter sampling."""

    base_cable: CableParameters = Field(default_factory=CableParameters)
    base_source_load: SourceLoadParameters = Field(default_factory=SourceLoadParameters)
    cable_variation: CableVariationConfig = Field(default_factory=CableVariationConfig)
    fault_location_km_range: tuple[float, float] = (0.0, 10.0)
    endpoint_margin_km: float = Field(gt=0.0, le=0.25, default=0.001)
    fault_resistance_ohm_range: tuple[float, float] = (0.1, 100.0)
    high_r_resistance_ohm_range: tuple[float, float] = (100.0, 1000.0)
    ground_resistance_ohm_range: tuple[float, float] = (0.1, 100.0)
    inception_angle_deg_range: tuple[float, float] = (0.0, 360.0)
    load_power_mw_range: tuple[float, float] = (1.0, 10.0)
    load_power_factor_range: tuple[float, float] = (0.80, 0.98)
    resistance_sampling: Literal["uniform", "log_uniform"] = "log_uniform"
    sampling_rate_hz: float = Field(gt=0, default=50000.0)
    duration_sec: float = Field(gt=0, default=0.2)
    pre_fault_duration_sec: float = Field(ge=0, default=0.04)
    num_pi_sections: int = Field(ge=4, le=200, default=20)
    measurement_end: Literal["sending", "receiving"] = "sending"
    high_r_nonlinear_arc: bool = True

    @model_validator(mode="after")
    def validate_sampling_bounds(self) -> ParameterSamplingConfig:
        min_length = (
            self.cable_variation.length_km_range[0]
            if (self.cable_variation.enabled and self.cable_variation.length_km_range is not None)
            else self.base_cable.length_km
        )
        max_length = (
            self.cable_variation.length_km_range[1]
            if (self.cable_variation.enabled and self.cable_variation.length_km_range is not None)
            else self.base_cable.length_km
        )

        loc_low, loc_high = self.fault_location_km_range
        if loc_low < 0.0:
            raise ValueError("fault_location_km_range lower bound must be >= 0.0.")
        if loc_low >= loc_high:
            raise ValueError("fault_location_km_range lower bound must be < upper bound.")
        if loc_high > max_length:
            raise ValueError(
                f"fault_location_km_range upper bound ({loc_high}) cannot exceed cable length ({max_length} km)."
            )
        if loc_low >= min_length - 2.0 * self.endpoint_margin_km:
            raise ValueError(
                f"fault_location_km_range lower bound ({loc_low}) leaves insufficient room below "
                f"minimum cable length ({min_length} km)."
            )
        if 2.0 * self.endpoint_margin_km >= min_length:
            raise ValueError("endpoint_margin_km is too large relative to cable length.")

        _validate_bounds(
            self.fault_resistance_ohm_range, "fault_resistance_ohm_range", strict_positive=True
        )
        _validate_bounds(
            self.high_r_resistance_ohm_range, "high_r_resistance_ohm_range", strict_positive=True
        )
        _validate_bounds(
            self.ground_resistance_ohm_range, "ground_resistance_ohm_range", strict_positive=True
        )

        ang_low, ang_high = self.inception_angle_deg_range
        if ang_low < 0.0 or ang_high > 360.0 or ang_low >= ang_high:
            raise ValueError("inception_angle_deg_range must satisfy 0.0 <= low < high <= 360.0.")

        _validate_bounds(self.load_power_mw_range, "load_power_mw_range", strict_positive=True)
        pf_low, pf_high = self.load_power_factor_range
        if pf_low < 0.1 or pf_high > 1.0 or pf_low >= pf_high:
            raise ValueError("load_power_factor_range must satisfy 0.1 <= low < high <= 1.0.")

        if self.pre_fault_duration_sec >= self.duration_sec:
            raise ValueError("pre_fault_duration_sec must be strictly less than duration_sec.")
        return self

    @classmethod
    def from_app_settings(
        cls,
        settings: AppSettings,
        *,
        enable_cable_variation: bool = False,
        cable_variation_pct: float | None = None,
        fault_location_km_range: tuple[float, float] = (0.0, 10.0),
    ) -> ParameterSamplingConfig:
        """Build a ParameterSamplingConfig initialized from config.yaml settings."""
        var_pct = (
            cable_variation_pct
            if cable_variation_pct is not None
            else settings.dataset.cable_variation_pct
        )
        cable_params = CableParameters.from_cable_config(settings.cable)
        clipped_loc = (
            fault_location_km_range[0],
            min(fault_location_km_range[1], cable_params.length_km),
        )
        return cls(
            base_cable=cable_params,
            base_source_load=SourceLoadParameters(
                source_resistance_ohm=settings.simulation.source_resistance_ohm,
                source_inductance_mh=settings.simulation.source_inductance_mh,
                load_power_mw=settings.simulation.load_power_mw,
                load_power_factor=settings.simulation.load_power_factor,
            ),
            cable_variation=CableVariationConfig(
                enabled=enable_cable_variation,
                resistance_pct_variation=var_pct,
                inductance_pct_variation=var_pct,
                capacitance_pct_variation=var_pct,
                conductance_pct_variation=var_pct,
                zero_sequence_pct_variation=var_pct,
            ),
            fault_location_km_range=clipped_loc,
            fault_resistance_ohm_range=settings.simulation.fault_resistance_ohm_range,
            high_r_resistance_ohm_range=settings.simulation.high_r_resistance_ohm_range,
            ground_resistance_ohm_range=settings.simulation.fault_resistance_ohm_range,
            inception_angle_deg_range=settings.simulation.inception_angle_deg_range,
            load_power_mw_range=settings.dataset.load_power_mw_range,
            load_power_factor_range=settings.dataset.load_power_factor_range,
            resistance_sampling=settings.dataset.resistance_sampling,
            sampling_rate_hz=settings.simulation.sampling_rate_hz,
            duration_sec=settings.simulation.duration_sec,
            pre_fault_duration_sec=settings.simulation.pre_fault_duration_sec,
            num_pi_sections=settings.simulation.num_pi_sections,
            measurement_end=settings.simulation.measurement_end,
        )


def allocate_class_counts(
    *,
    total_samples: int,
    mode: Literal["balanced", "weights", "counts"] = "balanced",
    class_weights: dict[OperatingClass, float] | None = None,
    class_counts: dict[OperatingClass, int] | None = None,
    allowed_classes: tuple[OperatingClass, ...] = OPERATING_CLASS_ORDER,
) -> dict[OperatingClass, int]:
    """Compute exact integer sample counts per operating class summing to total_samples."""
    if total_samples <= 0:
        raise DomainValidationError("total_samples must be >= 1.")
    if not allowed_classes:
        raise DomainValidationError("allowed_classes must not be empty.")

    if mode == "balanced":
        n_cls = len(allowed_classes)
        base, rem = divmod(total_samples, n_cls)
        return {
            op_class: base + (1 if idx < rem else 0)
            for idx, op_class in enumerate(allowed_classes)
        }

    if mode == "weights":
        if not class_weights:
            raise DomainValidationError("class_weights must be provided when mode='weights'.")
        for op_class, weight in class_weights.items():
            if op_class not in allowed_classes:
                raise DomainValidationError(f"Unsupported class '{op_class}' in class_weights.")
            if weight < 0.0:
                raise DomainValidationError(f"Class weight for {op_class.value} must be >= 0.")
        total_weight = sum(class_weights.get(c, 0.0) for c in allowed_classes)
        if total_weight <= 0.0:
            raise DomainValidationError("Sum of class_weights must be strictly positive.")

        exact_quotas = {
            c: (class_weights.get(c, 0.0) / total_weight) * total_samples
            for c in allowed_classes
        }
        floors = {c: int(np.floor(val)) for c, val in exact_quotas.items()}
        remainder = total_samples - sum(floors.values())
        # Largest-remainder (Hamilton) allocation for deterministic exact sum.
        by_remainder = sorted(
            allowed_classes,
            key=lambda c: (exact_quotas[c] - floors[c], -OPERATING_CLASS_ORDER.index(c)),
            reverse=True,
        )
        for c in by_remainder[:remainder]:
            floors[c] += 1
        return floors

    if mode == "counts":
        if not class_counts:
            raise DomainValidationError("class_counts must be provided when mode='counts'.")
        resolved: dict[OperatingClass, int] = {}
        for op_class, count in class_counts.items():
            if op_class not in allowed_classes:
                raise DomainValidationError(f"Unsupported class '{op_class}' in class_counts.")
            if count < 0:
                raise DomainValidationError(f"Count for {op_class.value} must be >= 0.")
            resolved[op_class] = count
        for c in allowed_classes:
            resolved.setdefault(c, 0)
        if sum(resolved.values()) != total_samples:
            raise DomainValidationError(
                f"Sum of class_counts ({sum(resolved.values())}) must equal total_samples ({total_samples})."
            )
        return resolved

    raise DomainValidationError(f"Unsupported class distribution mode: '{mode}'.")


@dataclass(slots=True)
class SampledScenarioParameters:
    """Raw sampled parameters prior to ScenarioBuilder labeling and invariant checks."""

    operating_class: OperatingClass
    fault_phases: tuple[PhaseLiteral, ...]
    fault_location_km: float | None
    fault_resistance_ohm: float | None
    ground_resistance_ohm: float | None
    inception_angle_deg: float
    cable_parameters: CableParameters
    source_load_parameters: SourceLoadParameters


class ParameterSampler:
    """Deterministic seeded RNG sampler producing valid electrical & fault parameter combinations."""

    def __init__(self, config: ParameterSamplingConfig, *, seed: int = 42) -> None:
        if seed < 0:
            raise DomainValidationError("random_seed must be >= 0.")
        self.config = config
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def _sample_resistance(self, bounds: tuple[float, float]) -> float:
        low, high = bounds
        if self.config.resistance_sampling == "log_uniform":
            val = float(np.exp(self._rng.uniform(np.log(low), np.log(high))))
            return float(np.clip(val, low, high))
        return float(self._rng.uniform(low, high))

    def _perturb_positive(self, base_value: float, pct: float) -> float:
        if pct <= 0.0:
            return base_value
        factor = float(self._rng.uniform(1.0 - pct, 1.0 + pct))
        return max(1e-9, base_value * factor)

    def sample_cable_parameters(self) -> CableParameters:
        """Sample base or perturbed physical cable parameters within valid tolerances."""
        base = self.config.base_cable
        var = self.config.cable_variation
        if not var.enabled:
            return base.model_copy(deep=True)

        length_km = (
            float(self._rng.uniform(*var.length_km_range))
            if var.length_km_range is not None
            else base.length_km
        )
        cable_type = (
            var.cable_types[int(self._rng.integers(0, len(var.cable_types)))]
            if var.cable_types
            else base.cable_type
        )
        return CableParameters(
            profile_name=base.profile_name,
            cable_type=cable_type,
            length_km=round(length_km, 6),
            rated_voltage_kv=base.rated_voltage_kv,
            nominal_frequency_hz=base.nominal_frequency_hz,
            resistance_ohm_per_km=round(
                self._perturb_positive(base.resistance_ohm_per_km, var.resistance_pct_variation), 6
            ),
            inductance_mh_per_km=round(
                self._perturb_positive(base.inductance_mh_per_km, var.inductance_pct_variation), 6
            ),
            capacitance_uf_per_km=round(
                self._perturb_positive(base.capacitance_uf_per_km, var.capacitance_pct_variation), 6
            ),
            conductance_s_per_km=float(
                self._perturb_positive(base.conductance_s_per_km, var.conductance_pct_variation)
            ),
            zero_sequence_factor_r=max(
                1.0,
                round(
                    self._perturb_positive(
                        base.zero_sequence_factor_r, var.zero_sequence_pct_variation
                    ),
                    6,
                ),
            ),
            zero_sequence_factor_l=max(
                1.0,
                round(
                    self._perturb_positive(
                        base.zero_sequence_factor_l, var.zero_sequence_pct_variation
                    ),
                    6,
                ),
            ),
            zero_sequence_factor_c=min(
                1.5,
                max(
                    0.1,
                    round(
                        self._perturb_positive(
                            base.zero_sequence_factor_c, var.zero_sequence_pct_variation
                        ),
                        6,
                    ),
                ),
            ),
        )

    def sample_source_load_parameters(self) -> SourceLoadParameters:
        """Sample receiving-end load power and lagging power factor."""
        base_sl = self.config.base_source_load
        load_mw = float(self._rng.uniform(*self.config.load_power_mw_range))
        load_pf = float(self._rng.uniform(*self.config.load_power_factor_range))
        return SourceLoadParameters(
            source_resistance_ohm=base_sl.source_resistance_ohm,
            source_inductance_mh=base_sl.source_inductance_mh,
            load_power_mw=round(load_mw, 6),
            load_power_factor=round(load_pf, 6),
        )

    def sample_for_class(self, operating_class: OperatingClass) -> SampledScenarioParameters:
        """Sample a complete, physically consistent parameter tuple for an operating class."""
        cable_params = self.sample_cable_parameters()
        source_load = self.sample_source_load_parameters()
        ang_low, ang_high = self.config.inception_angle_deg_range
        inception_angle = round(float(self._rng.uniform(ang_low, ang_high)), 6) % 360.0

        phase_choices = FAULT_PHASE_OPTIONS[operating_class]
        fault_phases = phase_choices[int(self._rng.integers(0, len(phase_choices)))]

        if operating_class == OperatingClass.HEALTHY:
            return SampledScenarioParameters(
                operating_class=operating_class,
                fault_phases=(),
                fault_location_km=None,
                fault_resistance_ohm=None,
                ground_resistance_ohm=None,
                inception_angle_deg=inception_angle,
                cable_parameters=cable_params,
                source_load_parameters=source_load,
            )

        # Keep fault location strictly inside (0, cable_length_km) so pi-sections remain non-zero.
        margin = self.config.endpoint_margin_km
        loc_low = max(self.config.fault_location_km_range[0], margin)
        loc_high = min(self.config.fault_location_km_range[1], cable_params.length_km - margin)
        if loc_low >= loc_high:
            raise DomainValidationError(
                "Sampled cable length cannot accommodate fault_location_km_range with endpoint margin.",
                details={"loc_low": loc_low, "loc_high": loc_high, "length_km": cable_params.length_km},
            )
        fault_location = round(float(self._rng.uniform(loc_low, loc_high)), 6)

        if operating_class == OperatingClass.HIGH_R:
            fault_resistance = round(
                self._sample_resistance(self.config.high_r_resistance_ohm_range), 6
            )
        else:
            fault_resistance = round(
                self._sample_resistance(self.config.fault_resistance_ohm_range), 6
            )

        ground_resistance: float | None = None
        if operating_class == OperatingClass.LLG:
            ground_resistance = round(
                self._sample_resistance(self.config.ground_resistance_ohm_range), 6
            )

        return SampledScenarioParameters(
            operating_class=operating_class,
            fault_phases=fault_phases,
            fault_location_km=fault_location,
            fault_resistance_ohm=fault_resistance,
            ground_resistance_ohm=ground_resistance,
            inception_angle_deg=inception_angle,
            cable_parameters=cable_params,
            source_load_parameters=source_load,
        )

    def shuffle_class_schedule(self, class_counts: dict[OperatingClass, int]) -> list[OperatingClass]:
        """Expand class counts into a deterministically shuffled class sequence."""
        schedule: list[OperatingClass] = []
        for op_class in OPERATING_CLASS_ORDER:
            count = class_counts.get(op_class, 0)
            schedule.extend([op_class] * count)
        indices = self._rng.permutation(len(schedule))
        return [schedule[int(i)] for i in indices]
