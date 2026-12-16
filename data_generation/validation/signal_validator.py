"""Per-sample physical and numerical signal validator for offline waveform generation."""

from __future__ import annotations

from typing import Any

import numpy as np

from data_generation.config import OfflineGenerationConfig
from data_generation.simulation_engine.base_engine import (
    CHANNEL_NAMES,
    OperatingClass,
    SimulationRequest,
    SimulationResult,
)
from src.core.exceptions import SimulationValidationError
from src.dataset.scenario_builder import FaultScenario
from src.simulation.validator import SimulationValidator


class OfflineSignalValidator:
    """Validates six-channel waveforms, physical bounds, and class/parameter consistency."""

    def __init__(self, cfg: OfflineGenerationConfig) -> None:
        self.cfg = cfg
        self._core_validator = SimulationValidator()

    def validate_sample(
        self,
        scenario: FaultScenario,
        request: SimulationRequest,
        result: SimulationResult,
    ) -> tuple[bool, list[str], dict[str, float]]:
        """Validate dimensions, sampling frequency, finiteness, bounds, and fault label semantics."""
        reasons: list[str] = []
        v_cfg = self.cfg.validation
        b_cfg = self.cfg.sampling_bounds

        try:
            self._core_validator.validate(request, result)
        except SimulationValidationError as exc:
            reasons.append(exc.message)

        arr = result.to_array()
        expected_len = v_cfg.expected_sequence_length
        if arr.ndim != 2 or arr.shape != (expected_len, len(CHANNEL_NAMES)):
            reasons.append(
                f"Expected waveform shape ({expected_len}, {len(CHANNEL_NAMES)}), got {list(arr.shape)}."
            )

        if abs(result.metadata.sampling_rate_hz - v_cfg.expected_sampling_rate_hz) > 1e-3:
            reasons.append(
                f"Sampling rate {result.metadata.sampling_rate_hz} Hz != {v_cfg.expected_sampling_rate_hz} Hz."
            )

        if not np.all(np.isfinite(arr)):
            reasons.append("Waveform array contains NaN or Inf values.")
            return False, reasons, {}

        # Channel RMS and flatline checks
        ch_stats: dict[str, float] = {}
        for idx, ch_name in enumerate(CHANNEL_NAMES):
            sig = arr[:, idx]
            rms_val = float(np.sqrt(np.mean(np.square(sig))))
            std_val = float(np.std(sig))
            peak_val = float(np.max(np.abs(sig)))
            ch_stats[f"{ch_name.lower()}_rms_{'v' if ch_name.startswith('V') else 'a'}"] = rms_val
            if std_val < v_cfg.flatline_std_epsilon:
                reasons.append(f"Channel {ch_name} is flatlined/constant (std={std_val:.3e}).")
            if ch_name.startswith("V"):
                if rms_val < v_cfg.min_voltage_rms_v:
                    reasons.append(f"Voltage {ch_name} RMS {rms_val:.2f} V < {v_cfg.min_voltage_rms_v} V.")
                if peak_val > v_cfg.max_voltage_abs_v:
                    reasons.append(f"Voltage {ch_name} peak {peak_val:.1f} V exceeds {v_cfg.max_voltage_abs_v} V.")
            else:
                if rms_val < v_cfg.min_current_rms_a:
                    reasons.append(f"Current {ch_name} RMS {rms_val:.2f} A < {v_cfg.min_current_rms_a} A.")
                if peak_val > v_cfg.max_current_abs_a:
                    reasons.append(f"Current {ch_name} peak {peak_val:.1f} A exceeds {v_cfg.max_current_abs_a} A.")

        # Class & physical parameter semantics checks
        op = scenario.label.operating_class
        if result.metadata.operating_class != op:
            reasons.append(
                f"Simulated metadata class {result.metadata.operating_class.value} != {op.value}."
            )
        if op == OperatingClass.HEALTHY:
            if scenario.label.fault_location_km is not None or scenario.label.fault_resistance_ohm is not None:
                reasons.append("HEALTHY sample must have null fault_location_km and fault_resistance_ohm.")
            if result.metadata.fault_location_km is not None or result.metadata.fault_resistance_ohm is not None:
                reasons.append("HEALTHY simulation metadata must not carry injected fault parameters.")
        elif op == OperatingClass.HIGH_R:
            r_ohm = scenario.label.fault_resistance_ohm
            if r_ohm is None or r_ohm < b_cfg.high_r_threshold_ohm:
                reasons.append(
                    f"HIGH_R resistance ({r_ohm}) is below configured threshold {b_cfg.high_r_threshold_ohm} ohm."
                )
        else:
            r_ohm = scenario.label.fault_resistance_ohm
            if r_ohm is None or r_ohm >= b_cfg.high_r_threshold_ohm:
                reasons.append(
                    f"Standard fault {op.value} resistance ({r_ohm}) must stay below HIGH_R threshold {b_cfg.high_r_threshold_ohm} ohm."
                )

        if op != OperatingClass.HEALTHY:
            loc = scenario.label.fault_location_km
            if loc is None or not (0.0 < loc < scenario.cable_parameters.length_km):
                reasons.append(f"Fault location {loc} km outside valid cable bounds.")

        ch_stats["max_voltage_abs_v"] = float(np.max(np.abs(arr[:, :3])))
        ch_stats["max_current_abs_a"] = float(np.max(np.abs(arr[:, 3:])))
        return len(reasons) == 0, reasons, ch_stats
