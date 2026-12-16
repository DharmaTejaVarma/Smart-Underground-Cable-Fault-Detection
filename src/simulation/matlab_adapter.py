"""MATLAB/Simulink simulation engine adapter (used when MATLAB Engine & .slx model exist)."""

from __future__ import annotations

import importlib
import importlib.util
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from src.core.exceptions import SimulationError, SimulationUnavailableError
from src.core.logging import get_logger
from src.simulation.base import (
    CHANNEL_NAMES,
    BaseSimulationEngine,
    ChannelSummary,
    OperatingClass,
    SimulationMetadata,
    SimulationRequest,
    SimulationResult,
)

logger = get_logger("simulation.matlab_adapter")

MATLAB_ASSUMPTIONS = [
    "Simulink Simscape Electrical cable parameters are synchronized via workspace variables.",
    "Fault inception timing and six-channel measurements are sampled at the configured discrete rate.",
]

MATLAB_LIMITATIONS = [
    "Requires a licensed local MATLAB installation, Simscape Electrical toolbox, and MATLAB Engine for Python.",
    "Physical fidelity depends on the external .slx Simulink model configuration.",
]

FAULT_TYPE_TO_MATLAB_FLAGS: dict[OperatingClass, dict[str, int]] = {
    OperatingClass.HEALTHY: {"fault_a": 0, "fault_b": 0, "fault_c": 0, "fault_g": 0},
    OperatingClass.LG: {"fault_g": 1},
    OperatingClass.LL: {"fault_g": 0},
    OperatingClass.LLG: {"fault_g": 1},
    OperatingClass.LLL: {"fault_g": 0},
    OperatingClass.HIGH_R: {"fault_g": 1},
}


def compute_channel_summaries(
    channels: dict[str, np.ndarray],
    pre_fault_samples: int,
) -> dict[str, ChannelSummary]:
    """Compute per-channel min/max/RMS statistics across pre-fault and post-fault windows."""
    summaries: dict[str, ChannelSummary] = {}
    split_idx = max(1, min(pre_fault_samples, len(next(iter(channels.values()))) - 1))
    for name, signal in channels.items():
        pre = signal[:split_idx]
        post = signal[split_idx:]
        summaries[name] = ChannelSummary(
            min_value=float(np.min(signal)),
            max_value=float(np.max(signal)),
            rms_total=float(np.sqrt(np.mean(np.square(signal)))),
            rms_prefault=float(np.sqrt(np.mean(np.square(pre)))),
            rms_postfault=float(np.sqrt(np.mean(np.square(post)))),
            peak_abs=float(np.max(np.abs(signal))),
        )
    return summaries


class MatlabSimulinkSimulationEngine(BaseSimulationEngine):
    """Adapter delegating cable fault simulation to MATLAB/Simulink via MATLAB Engine."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        engine_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._model_path = Path(model_path) if model_path is not None else None
        self._engine_factory = engine_factory

    @property
    def backend_name(self) -> str:
        return "matlab_simulink"

    def _has_matlab_engine_package(self) -> bool:
        if self._engine_factory is not None:
            return True
        try:
            if importlib.util.find_spec("matlab") is None:
                return False
            return importlib.util.find_spec("matlab.engine") is not None
        except ModuleNotFoundError:
            return False

    def _model_exists(self) -> bool:
        return self._model_path is not None and self._model_path.exists()

    def is_available(self) -> bool:
        return self._has_matlab_engine_package() and self._model_exists()

    def availability_details(self) -> dict[str, Any]:
        has_pkg = self._has_matlab_engine_package()
        model_exists = self._model_exists()
        reasons: list[str] = []
        if not has_pkg:
            reasons.append("Python package 'matlab.engine' is not installed.")
        if self._model_path is None:
            reasons.append("No Simulink .slx model path is configured.")
        elif not model_exists:
            reasons.append(f"Configured Simulink model file was not found: {self._model_path}")
        return {
            "backend_name": self.backend_name,
            "available": has_pkg and model_exists,
            "matlab_engine_installed": has_pkg,
            "model_path": str(self._model_path) if self._model_path else None,
            "model_exists": model_exists,
            "reasons": reasons,
        }

    def get_capabilities(self) -> dict[str, Any]:
        return {
            "backend_name": self.backend_name,
            "available": self.is_available(),
            "is_validated_emt": True,
            "operating_classes": [item.value for item in OperatingClass],
            "channels": list(CHANNEL_NAMES),
        }

    def _build_workspace_variables(self, request: SimulationRequest) -> dict[str, float]:
        """Map SimulationRequest fields to Simulink base workspace parameters."""
        phases = set(request.fault_phases or ())
        base_flags = dict(FAULT_TYPE_TO_MATLAB_FLAGS[request.operating_class])
        if request.operating_class != OperatingClass.HEALTHY:
            base_flags["fault_a"] = int("A" in phases)
            base_flags["fault_b"] = int("B" in phases)
            base_flags["fault_c"] = int("C" in phases)

        omega = 2.0 * np.pi * request.cable.nominal_frequency_hz
        target_angle_rad = np.deg2rad(request.inception_angle_deg)
        # First angle crossing at or after pre_fault_duration_sec.
        k_cycles = np.ceil((omega * request.pre_fault_duration_sec - target_angle_rad) / (2.0 * np.pi))
        fault_time_sec = float((target_angle_rad + 2.0 * np.pi * k_cycles) / omega)

        return {
            "cable_length_km": float(request.cable.length_km),
            "rated_voltage_kv": float(request.cable.rated_voltage_kv),
            "nominal_frequency_hz": float(request.cable.nominal_frequency_hz),
            "r_ohm_per_km": float(request.cable.resistance_ohm_per_km),
            "l_h_per_km": float(request.cable.inductance_mh_per_km * 1e-3),
            "c_f_per_km": float(request.cable.capacitance_uf_per_km * 1e-6),
            "g_s_per_km": float(request.cable.conductance_s_per_km),
            "source_r_ohm": float(request.source_load.source_resistance_ohm),
            "source_l_h": float(request.source_load.source_inductance_mh * 1e-3),
            "load_power_mw": float(request.source_load.load_power_mw),
            "load_power_factor": float(request.source_load.load_power_factor),
            "fault_location_km": float(request.fault_location_km),
            "fault_resistance_ohm": float(request.fault_resistance_ohm or 10.0),
            "ground_resistance_ohm": float(request.ground_resistance_ohm or request.fault_resistance_ohm or 10.0),
            "fault_start_time_s": fault_time_sec,
            "sampling_rate_hz": float(request.sampling_rate_hz),
            "sample_time_s": float(1.0 / request.sampling_rate_hz),
            "sim_duration_s": float(request.duration_sec),
            "fault_a": float(base_flags["fault_a"]),
            "fault_b": float(base_flags["fault_b"]),
            "fault_c": float(base_flags["fault_c"]),
            "fault_g": float(base_flags["fault_g"]),
        }

    def _start_engine(self) -> Any:
        if self._engine_factory is not None:
            return self._engine_factory()
        matlab_engine_mod = importlib.import_module("matlab.engine")
        return matlab_engine_mod.start_matlab()

    def run(self, request: SimulationRequest) -> SimulationResult:
        if not self.is_available():
            details = self.availability_details()
            raise SimulationUnavailableError(
                "MATLAB/Simulink simulation adapter is not available in this environment.",
                details=details,
            )

        assert self._model_path is not None
        started = time.perf_counter()
        eng: Any = None
        try:
            eng = self._start_engine()
            eng.cd(str(self._model_path.parent.resolve()), nargout=0)
            workspace_vars = self._build_workspace_variables(request)
            for key, value in workspace_vars.items():
                eng.workspace[key] = value

            model_stem = self._model_path.stem
            eng.load_system(model_stem, nargout=0)
            sim_out = eng.sim(model_stem, nargout=1)

            time_s = np.asarray(sim_out["time_s"], dtype=np.float64).reshape(-1)
            channels = {
                ch: np.asarray(sim_out[ch], dtype=np.float64).reshape(-1)
                for ch in CHANNEL_NAMES
            }
        except SimulationUnavailableError:
            raise
        except Exception as exc:
            logger.exception("MATLAB/Simulink execution failed for model %s.", self._model_path)
            raise SimulationError(
                f"MATLAB/Simulink simulation failed: {exc}",
                details={"model_path": str(self._model_path), "operating_class": request.operating_class.value},
            ) from exc
        finally:
            if eng is not None:
                try:
                    eng.quit()
                except Exception:
                    logger.warning("Failed to cleanly quit MATLAB Engine session.")

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        pre_samples = int(round(workspace_vars["fault_start_time_s"] * request.sampling_rate_hz))
        actual_inception = (
            None
            if request.operating_class == OperatingClass.HEALTHY
            else float(workspace_vars["fault_start_time_s"])
        )

        metadata = SimulationMetadata(
            simulation_id=request.simulation_id,
            reproducibility_hash=request.reproducibility_hash(),
            backend_name=self.backend_name,
            backend_version="simulink-adapter-1.0",
            model_type="Simulink Simscape Electrical Model",
            is_validated_emt=True,
            operating_class=request.operating_class,
            fault_phases=list(request.fault_phases or ()),
            fault_location_km=(
                None if request.operating_class == OperatingClass.HEALTHY else request.fault_location_km
            ),
            fault_resistance_ohm=(
                None if request.operating_class == OperatingClass.HEALTHY else request.fault_resistance_ohm
            ),
            ground_resistance_ohm=(
                request.ground_resistance_ohm
                if request.operating_class == OperatingClass.LLG
                else None
            ),
            inception_angle_deg=request.inception_angle_deg,
            actual_inception_time_sec=actual_inception,
            sampling_rate_hz=request.sampling_rate_hz,
            duration_sec=request.duration_sec,
            pre_fault_duration_sec=request.pre_fault_duration_sec,
            num_samples=int(len(time_s)),
            channel_names=list(CHANNEL_NAMES),
            measurement_end=request.measurement_end,
            cable_parameters=request.cable,
            source_load_parameters=request.source_load,
            channel_stats=compute_channel_summaries(channels, pre_samples),
            assumptions=list(MATLAB_ASSUMPTIONS),
            limitations=list(MATLAB_LIMITATIONS),
            execution_time_ms=round(elapsed_ms, 3),
        )
        return SimulationResult(
            time_s=time_s,
            va=channels["Va"],
            vb=channels["Vb"],
            vc=channels["Vc"],
            ia=channels["Ia"],
            ib=channels["Ib"],
            ic=channels["Ic"],
            metadata=metadata,
        )
