"""Abstract simulation engine interface, request/response schemas, and metadata models."""

from __future__ import annotations

import hashlib
import json
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator

if TYPE_CHECKING:
    from src.core.config import AppSettings, CableConfig

CHANNEL_NAMES: tuple[str, ...] = ("Va", "Vb", "Vc", "Ia", "Ib", "Ic")
PHASE_NAMES: tuple[str, str, str] = ("A", "B", "C")


class OperatingClass(str, Enum):
    """Supported underground cable operating and fault classes."""

    HEALTHY = "HEALTHY"
    LG = "LG"
    LL = "LL"
    LLG = "LLG"
    LLL = "LLL"
    HIGH_R = "HIGH_R"


DEFAULT_PHASES_BY_CLASS: dict[OperatingClass, tuple[Literal["A", "B", "C"], ...]] = {
    OperatingClass.HEALTHY: (),
    OperatingClass.LG: ("A",),
    OperatingClass.LL: ("A", "B"),
    OperatingClass.LLG: ("A", "B"),
    OperatingClass.LLL: ("A", "B", "C"),
    OperatingClass.HIGH_R: ("A",),
}


class CableParameters(BaseModel):
    """Electrical and geometric parameters of the three-phase underground cable."""

    profile_name: str = "XLPE-11kV-Reference-10km"
    cable_type: Literal["XLPE", "PILC", "EPR"] = "XLPE"
    length_km: float = Field(gt=0, default=10.0)
    rated_voltage_kv: float = Field(gt=0, default=11.0)
    nominal_frequency_hz: float = Field(gt=0, default=50.0)
    resistance_ohm_per_km: float = Field(gt=0, default=0.32)
    inductance_mh_per_km: float = Field(gt=0, default=0.38)
    capacitance_uf_per_km: float = Field(gt=0, default=0.21)
    conductance_s_per_km: float = Field(ge=0, default=1.0e-6)
    zero_sequence_factor_r: float = Field(ge=1.0, default=2.5)
    zero_sequence_factor_l: float = Field(ge=1.0, default=2.5)
    zero_sequence_factor_c: float = Field(gt=0.0, le=1.5, default=0.6)

    @classmethod
    def from_cable_config(cls, cfg: CableConfig) -> CableParameters:
        """Build CableParameters from application CableConfig."""
        return cls(
            profile_name=cfg.default_profile_name,
            cable_type=cfg.cable_type,
            length_km=cfg.length_km,
            rated_voltage_kv=cfg.rated_voltage_kv,
            nominal_frequency_hz=cfg.nominal_frequency_hz,
            resistance_ohm_per_km=cfg.resistance_ohm_per_km,
            inductance_mh_per_km=cfg.inductance_mh_per_km,
            capacitance_uf_per_km=cfg.capacitance_uf_per_km,
            conductance_s_per_km=cfg.conductance_s_per_km,
            zero_sequence_factor_r=cfg.zero_sequence_factor_r,
            zero_sequence_factor_l=cfg.zero_sequence_factor_l,
            zero_sequence_factor_c=cfg.zero_sequence_factor_c,
        )


class SourceLoadParameters(BaseModel):
    """Sending-end Thevenin source and receiving-end three-phase load configuration."""

    source_resistance_ohm: float = Field(gt=0, default=0.5)
    source_inductance_mh: float = Field(ge=0, default=5.0)
    load_power_mw: float = Field(gt=0, default=5.0)
    load_power_factor: float = Field(gt=0.1, le=1.0, default=0.90)


class SimulationRequest(BaseModel):
    """Complete, reproducible specification for a single cable fault simulation run."""

    simulation_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    operating_class: OperatingClass
    fault_phases: tuple[Literal["A", "B", "C"], ...] | None = None
    fault_location_km: float = Field(gt=0, default=5.0)
    fault_resistance_ohm: float | None = Field(default=None, gt=0)
    ground_resistance_ohm: float | None = Field(default=None, gt=0)
    inception_angle_deg: float = Field(ge=0.0, le=360.0, default=0.0)
    sampling_rate_hz: float = Field(gt=0, default=50000.0)
    duration_sec: float = Field(gt=0, default=0.2)
    pre_fault_duration_sec: float = Field(ge=0, default=0.04)
    num_pi_sections: int = Field(ge=4, le=200, default=20)
    measurement_end: Literal["sending", "receiving"] = "sending"
    high_r_nonlinear_arc: bool = True
    enforce_resistance_bounds: bool = True
    standard_resistance_range_ohm: tuple[float, float] = (0.1, 100.0)
    high_r_resistance_range_ohm: tuple[float, float] = (100.0, 1000.0)
    cable: CableParameters = Field(default_factory=CableParameters)
    source_load: SourceLoadParameters = Field(default_factory=SourceLoadParameters)

    @model_validator(mode="after")
    def validate_scenario(self) -> SimulationRequest:
        if self.pre_fault_duration_sec >= self.duration_sec:
            raise ValueError("pre_fault_duration_sec must be strictly less than duration_sec.")

        # Ensure at least one full AC cycle remains after pre-fault onset for fault observation.
        min_post_fault = 0.5 / self.cable.nominal_frequency_hz
        if (self.duration_sec - self.pre_fault_duration_sec) < min_post_fault:
            raise ValueError(
                "Simulation duration must allow at least half a nominal cycle after pre_fault_duration_sec."
            )

        if self.fault_phases is None:
            self.fault_phases = DEFAULT_PHASES_BY_CLASS[self.operating_class]
        else:
            unique_phases = tuple(dict.fromkeys(self.fault_phases))
            if len(unique_phases) != len(self.fault_phases):
                raise ValueError("fault_phases must not contain duplicate phases.")
            self.fault_phases = unique_phases

        expected_counts = {
            OperatingClass.HEALTHY: (0,),
            OperatingClass.LG: (1,),
            OperatingClass.LL: (2,),
            OperatingClass.LLG: (2,),
            OperatingClass.LLL: (3,),
            OperatingClass.HIGH_R: (1, 2, 3),
        }
        allowed_counts = expected_counts[self.operating_class]
        if len(self.fault_phases) not in allowed_counts:
            raise ValueError(
                f"Operating class '{self.operating_class.value}' requires {allowed_counts} "
                f"fault phase(s), got {len(self.fault_phases)} ({self.fault_phases})."
            )

        if self.operating_class != OperatingClass.HEALTHY:
            if not (0.0 < self.fault_location_km < self.cable.length_km):
                raise ValueError(
                    f"fault_location_km ({self.fault_location_km}) must satisfy "
                    f"0 < fault_location_km < cable.length_km ({self.cable.length_km})."
                )

            if self.fault_resistance_ohm is None:
                self.fault_resistance_ohm = (
                    250.0 if self.operating_class == OperatingClass.HIGH_R else 10.0
                )

            if self.enforce_resistance_bounds:
                if self.operating_class == OperatingClass.HIGH_R:
                    r_min, r_max = self.high_r_resistance_range_ohm
                    if not (r_min <= self.fault_resistance_ohm <= r_max):
                        raise ValueError(
                            f"HIGH_R fault_resistance_ohm ({self.fault_resistance_ohm}) must lie within "
                            f"[{r_min}, {r_max}] ohm."
                        )
                else:
                    r_min, r_max = self.standard_resistance_range_ohm
                    if not (r_min <= self.fault_resistance_ohm <= r_max):
                        raise ValueError(
                            f"fault_resistance_ohm ({self.fault_resistance_ohm}) must lie within "
                            f"[{r_min}, {r_max}] ohm."
                        )

            if self.operating_class == OperatingClass.LLG and self.ground_resistance_ohm is None:
                self.ground_resistance_ohm = self.fault_resistance_ohm
        else:
            # Healthy runs do not inject a fault; retain safe defaults in metadata.
            if self.fault_resistance_ohm is None:
                self.fault_resistance_ohm = 10.0

        return self

    @classmethod
    def from_app_settings(
        cls,
        settings: AppSettings,
        *,
        operating_class: OperatingClass,
        fault_phases: tuple[Literal["A", "B", "C"], ...] | None = None,
        fault_location_km: float | None = None,
        fault_resistance_ohm: float | None = None,
        ground_resistance_ohm: float | None = None,
        inception_angle_deg: float = 0.0,
        load_power_mw: float | None = None,
        load_power_factor: float | None = None,
        duration_sec: float | None = None,
        sampling_rate_hz: float | None = None,
        measurement_end: Literal["sending", "receiving"] | None = None,
        enforce_resistance_bounds: bool = True,
    ) -> SimulationRequest:
        """Create a SimulationRequest populated from application settings and caller overrides."""
        cable = CableParameters.from_cable_config(settings.cable)
        source_load = SourceLoadParameters(
            source_resistance_ohm=settings.simulation.source_resistance_ohm,
            source_inductance_mh=settings.simulation.source_inductance_mh,
            load_power_mw=(
                load_power_mw if load_power_mw is not None else settings.simulation.load_power_mw
            ),
            load_power_factor=(
                load_power_factor
                if load_power_factor is not None
                else settings.simulation.load_power_factor
            ),
        )
        default_loc = round(cable.length_km / 2.0, 4)
        return cls(
            operating_class=operating_class,
            fault_phases=fault_phases,
            fault_location_km=fault_location_km if fault_location_km is not None else default_loc,
            fault_resistance_ohm=fault_resistance_ohm,
            ground_resistance_ohm=ground_resistance_ohm,
            inception_angle_deg=inception_angle_deg,
            sampling_rate_hz=(
                sampling_rate_hz
                if sampling_rate_hz is not None
                else settings.simulation.sampling_rate_hz
            ),
            duration_sec=(
                duration_sec if duration_sec is not None else settings.simulation.duration_sec
            ),
            pre_fault_duration_sec=settings.simulation.pre_fault_duration_sec,
            num_pi_sections=settings.simulation.num_pi_sections,
            measurement_end=(
                measurement_end
                if measurement_end is not None
                else settings.simulation.measurement_end
            ),
            enforce_resistance_bounds=enforce_resistance_bounds,
            standard_resistance_range_ohm=settings.simulation.fault_resistance_ohm_range,
            high_r_resistance_range_ohm=settings.simulation.high_r_resistance_ohm_range,
            cable=cable,
            source_load=source_load,
        )

    def reproducible_payload(self) -> dict[str, Any]:
        """Return deterministic configuration dictionary excluding unique run ID."""
        data = self.model_dump(mode="json")
        data.pop("simulation_id", None)
        return data

    def reproducibility_hash(self) -> str:
        """Compute deterministic SHA-256 hash over all physical & solver parameters."""
        canonical = json.dumps(self.reproducible_payload(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ChannelSummary(BaseModel):
    """Numerical summary metrics for a single simulated electrical channel."""

    min_value: float
    max_value: float
    rms_total: float
    rms_prefault: float
    rms_postfault: float
    peak_abs: float


class SimulationMetadata(BaseModel):
    """Comprehensive metadata describing a simulation run, model assumptions, and signal stats."""

    simulation_id: str
    reproducibility_hash: str
    backend_name: str
    backend_version: str
    model_type: str
    is_validated_emt: bool
    operating_class: OperatingClass
    fault_phases: list[str]
    fault_location_km: float | None
    fault_resistance_ohm: float | None
    ground_resistance_ohm: float | None
    inception_angle_deg: float
    actual_inception_time_sec: float | None
    sampling_rate_hz: float
    duration_sec: float
    pre_fault_duration_sec: float
    num_samples: int
    channel_names: list[str]
    measurement_end: str
    cable_parameters: CableParameters
    source_load_parameters: SourceLoadParameters
    channel_stats: dict[str, ChannelSummary]
    assumptions: list[str]
    limitations: list[str]
    execution_time_ms: float
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(slots=True)
class SimulationResult:
    """Container holding six-channel waveforms and validated simulation metadata."""

    time_s: np.ndarray
    va: np.ndarray
    vb: np.ndarray
    vc: np.ndarray
    ia: np.ndarray
    ib: np.ndarray
    ic: np.ndarray
    metadata: SimulationMetadata

    def channel_dict(self) -> dict[str, np.ndarray]:
        """Return mapping from standard channel names to 1-D NumPy arrays."""
        return {
            "Va": self.va,
            "Vb": self.vb,
            "Vc": self.vc,
            "Ia": self.ia,
            "Ib": self.ib,
            "Ic": self.ic,
        }

    def to_array(self, *, channels_first: bool = False) -> np.ndarray:
        """Stack the 6 channels into shape (N, 6) or (6, N)."""
        stacked = np.vstack([self.va, self.vb, self.vc, self.ia, self.ib, self.ic])
        return stacked if channels_first else stacked.T

    def to_dataframe(self) -> pd.DataFrame:
        """Return waveforms as a pandas DataFrame with time_s and 6 channels."""
        return pd.DataFrame(
            {
                "time_s": self.time_s,
                "Va": self.va,
                "Vb": self.vb,
                "Vc": self.vc,
                "Ia": self.ia,
                "Ib": self.ib,
                "Ic": self.ic,
            }
        )


class BaseSimulationEngine(ABC):
    """Abstract interface that all electrical cable simulation backends must implement."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Unique identifier of the simulation backend (e.g., 'python_pi_cascade', 'matlab_simulink')."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if all runtime dependencies for this backend are available."""

    @abstractmethod
    def availability_details(self) -> dict[str, Any]:
        """Return structured diagnostics explaining backend availability."""

    @abstractmethod
    def get_capabilities(self) -> dict[str, Any]:
        """Return supported operating classes, solver type, and physical scope."""

    @abstractmethod
    def run(self, request: SimulationRequest) -> SimulationResult:
        """Execute a simulation for the provided SimulationRequest and return 6-channel waveforms."""
