"""Python pi-cascade cable simulation engine and pre-generation physical sanity verification."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from data_generation.config import OfflineGenerationConfig
from data_generation.simulation_engine.base_engine import (
    BaseSimulationEngine,
    CableParameters,
    OperatingClass,
    SimulationRequest,
    SourceLoadParameters,
)
from data_generation.simulation_engine.matlab_engine import MatlabSimulinkSimulationEngine
from src.simulation.python_adapter import PythonCableSimulationEngine


def select_simulation_engine(
    adapter: Literal["auto", "python", "matlab"] = "auto",
    *,
    matlab_model_path: str | Path | None = None,
) -> BaseSimulationEngine:
    """Prefer MATLAB/Simulink when configured and available; otherwise use Python pi-cascade solver."""
    matlab_engine = MatlabSimulinkSimulationEngine(
        model_path=Path(matlab_model_path) if matlab_model_path else None
    )
    if adapter == "matlab":
        if not matlab_engine.is_available():
            raise RuntimeError("MATLAB/Simulink engine requested, but matlab.engine or model path is unavailable.")
        return matlab_engine
    if adapter == "auto" and matlab_engine.is_available():
        return matlab_engine
    return PythonCableSimulationEngine()


def verify_engine_health(
    engine: BaseSimulationEngine,
    cfg: OfflineGenerationConfig,
) -> dict[str, dict[str, float]]:
    """Run a quick physical sanity check on HEALTHY vs LG/HIGH_R before large batch generation."""
    cable = CableParameters(
        profile_name=cfg.cable.profile_name,
        cable_type=cfg.cable.cable_type,
        length_km=cfg.cable.length_km,
        rated_voltage_kv=cfg.cable.rated_voltage_kv,
        nominal_frequency_hz=cfg.cable.nominal_frequency_hz,
        resistance_ohm_per_km=cfg.cable.resistance_ohm_per_km,
        inductance_mh_per_km=cfg.cable.inductance_mh_per_km,
        capacitance_uf_per_km=cfg.cable.capacitance_uf_per_km,
        conductance_s_per_km=cfg.cable.conductance_s_per_km,
        zero_sequence_factor_r=cfg.cable.zero_sequence_factor_r,
        zero_sequence_factor_l=cfg.cable.zero_sequence_factor_l,
        zero_sequence_factor_c=cfg.cable.zero_sequence_factor_c,
    )
    summary: dict[str, dict[str, float]] = {}

    healthy_req = SimulationRequest(
        operating_class=OperatingClass.HEALTHY,
        fault_phases=(),
        fault_location_km=cfg.cable.length_km / 2.0,
        sampling_rate_hz=cfg.simulation.sampling_rate_hz,
        duration_sec=cfg.simulation.duration_sec,
        pre_fault_duration_sec=cfg.simulation.pre_fault_duration_sec,
        num_pi_sections=cfg.simulation.num_pi_sections,
        cable=cable,
        source_load=SourceLoadParameters(),
    )
    h_res = engine.run(healthy_req)
    h_arr = h_res.to_array()
    if not np.all(np.isfinite(h_arr)):
        raise RuntimeError("Simulation engine health check failed: non-finite values in HEALTHY waveform.")
    h_ia_rms = float(np.sqrt(np.mean(np.square(h_res.ia))))
    summary["HEALTHY"] = {"ia_rms": h_ia_rms, "va_rms": float(np.sqrt(np.mean(np.square(h_res.va))))}

    lg_req = SimulationRequest(
        operating_class=OperatingClass.LG,
        fault_phases=("A",),
        fault_location_km=min(4.0, cfg.cable.length_km * 0.4),
        fault_resistance_ohm=5.0,
        ground_resistance_ohm=1.0,
        inception_angle_deg=45.0,
        sampling_rate_hz=cfg.simulation.sampling_rate_hz,
        duration_sec=cfg.simulation.duration_sec,
        pre_fault_duration_sec=cfg.simulation.pre_fault_duration_sec,
        num_pi_sections=cfg.simulation.num_pi_sections,
        cable=cable,
        source_load=SourceLoadParameters(),
    )
    lg_res = engine.run(lg_req)
    lg_ia_peak = float(np.max(np.abs(lg_res.ia)))
    if not np.all(np.isfinite(lg_res.to_array())) or lg_ia_peak <= h_ia_rms:
        raise RuntimeError("Simulation engine health check failed: LG fault current did not exceed nominal load.")
    summary["LG"] = {"ia_peak": lg_ia_peak, "ia_rms": float(np.sqrt(np.mean(np.square(lg_res.ia))))}
    return summary


__all__ = [
    "PythonCableSimulationEngine",
    "select_simulation_engine",
    "verify_engine_health",
]
