"""Validation of simulation output dimensions, sampling frequency, and numerical sanity."""

from __future__ import annotations

import numpy as np

from src.core.exceptions import SimulationValidationError
from src.simulation.base import (
    CHANNEL_NAMES,
    OperatingClass,
    SimulationRequest,
    SimulationResult,
)


class SimulationValidator:
    """Validates six-channel simulation waveforms and metadata invariants."""

    def validate(self, request: SimulationRequest, result: SimulationResult) -> None:
        """Raise SimulationValidationError if dimensions, sampling rate, or values are invalid."""
        expected_samples = int(round(request.duration_sec * request.sampling_rate_hz))
        time_s = result.time_s

        if time_s.ndim != 1:
            raise SimulationValidationError(
                "Simulation time_s vector must be 1-dimensional.",
                details={"ndim": int(time_s.ndim), "shape": list(time_s.shape)},
            )
        if len(time_s) != expected_samples:
            raise SimulationValidationError(
                "Simulation sample count does not match duration_sec * sampling_rate_hz.",
                details={"expected_samples": expected_samples, "actual_samples": int(len(time_s))},
            )
        if not np.all(np.isfinite(time_s)):
            raise SimulationValidationError("Simulation time_s contains NaN or Inf values.")

        if abs(float(time_s[0])) > 1e-12:
            raise SimulationValidationError(
                "Simulation time_s must start at 0.0 s.",
                details={"t0": float(time_s[0])},
            )

        expected_dt = 1.0 / request.sampling_rate_hz
        diffs = np.diff(time_s)
        if not np.all(diffs > 0.0):
            raise SimulationValidationError("Simulation time_s must be strictly monotonically increasing.")
        if not np.allclose(diffs, expected_dt, rtol=1e-5, atol=1e-12):
            observed_fs = 1.0 / float(np.mean(diffs))
            raise SimulationValidationError(
                "Observed waveform sampling frequency deviates from configured sampling_rate_hz.",
                details={
                    "expected_sampling_rate_hz": request.sampling_rate_hz,
                    "observed_sampling_rate_hz": observed_fs,
                },
            )

        channels = result.channel_dict()
        if tuple(channels.keys()) != CHANNEL_NAMES:
            raise SimulationValidationError(
                "Simulation output channels do not match required six-channel schema.",
                details={"expected": list(CHANNEL_NAMES), "actual": list(channels.keys())},
            )

        for name, arr in channels.items():
            if arr.ndim != 1 or len(arr) != expected_samples:
                raise SimulationValidationError(
                    f"Channel '{name}' has invalid shape.",
                    details={"expected_length": expected_samples, "shape": list(arr.shape)},
                )
            if not np.all(np.isfinite(arr)):
                raise SimulationValidationError(
                    f"Channel '{name}' contains non-finite (NaN/Inf) numerical values."
                )

        # Verify stacked (N, 6) array shape.
        stacked = result.to_array()
        if stacked.shape != (expected_samples, 6):
            raise SimulationValidationError(
                "Stacked waveform matrix shape mismatch.",
                details={"expected_shape": [expected_samples, 6], "actual_shape": list(stacked.shape)},
            )

        # Physical sanity check: pre-fault phase RMS voltage must sit in a plausible band
        # around nominal V_ll / sqrt(3).
        v_ph_nominal_rms = (request.cable.rated_voltage_kv * 1e3) / np.sqrt(3.0)
        pre_samples = max(
            10,
            min(
                expected_samples - 1,
                int(round(request.pre_fault_duration_sec * request.sampling_rate_hz)),
            ),
        )
        for v_name in ("Va", "Vb", "Vc"):
            v_pre_rms = float(np.sqrt(np.mean(np.square(channels[v_name][:pre_samples]))))
            if not (0.5 * v_ph_nominal_rms <= v_pre_rms <= 1.5 * v_ph_nominal_rms):
                raise SimulationValidationError(
                    f"Channel '{v_name}' pre-fault RMS ({v_pre_rms:.2f} V) is outside plausible "
                    f"bounds around nominal {v_ph_nominal_rms:.2f} V.",
                    details={"channel": v_name, "v_pre_rms": v_pre_rms, "nominal": v_ph_nominal_rms},
                )

        # Numerical stability bound: currents should remain finite and physically plausible (< 500 kA).
        max_abs_current = max(float(np.max(np.abs(channels[c]))) for c in ("Ia", "Ib", "Ic"))
        if max_abs_current > 5.0e5:
            raise SimulationValidationError(
                "Simulated current exceeded physical numerical stability threshold (500 kA).",
                details={"max_abs_current_a": max_abs_current},
            )

        # Verify metadata consistency.
        if result.metadata.num_samples != expected_samples:
            raise SimulationValidationError(
                "Metadata num_samples disagrees with waveform length.",
                details={"metadata": result.metadata.num_samples, "waveform": expected_samples},
            )
        if result.metadata.operating_class != request.operating_class:
            raise SimulationValidationError(
                "Metadata operating_class disagrees with SimulationRequest."
            )
        if abs(result.metadata.sampling_rate_hz - request.sampling_rate_hz) > 1e-6:
            raise SimulationValidationError(
                "Metadata sampling_rate_hz disagrees with SimulationRequest."
            )

        # For HEALTHY runs, verify steady-state balance (minimal pre- vs post-fault RMS drift).
        if request.operating_class == OperatingClass.HEALTHY:
            for ch in CHANNEL_NAMES:
                stats = result.metadata.channel_stats[ch]
                if stats.rms_prefault > 1e-3:
                    drift = abs(stats.rms_postfault - stats.rms_prefault) / stats.rms_prefault
                    if drift > 0.05:
                        raise SimulationValidationError(
                            f"HEALTHY simulation channel '{ch}' exhibited unexpected RMS drift ({drift:.2%})."
                        )
