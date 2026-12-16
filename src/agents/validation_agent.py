"""Validation agent enforcing six-channel waveform quality and ground-truth label integrity."""

from __future__ import annotations

import math

import numpy as np

from src.core.exceptions import SimulationValidationError
from src.dataset.scenario_builder import FaultScenario
from src.simulation.base import CHANNEL_NAMES, OperatingClass, SimulationResult
from src.simulation.validator import SimulationValidator


class ValidationAgent:
    """Validates simulated waveforms and verifies scenario/metadata label consistency."""

    def __init__(self, waveform_validator: SimulationValidator | None = None) -> None:
        self.waveform_validator = waveform_validator or SimulationValidator()

    def validate_waveforms(
        self,
        scenario: FaultScenario,
        result: SimulationResult,
    ) -> tuple[bool, list[str]]:
        """Validate dimensions, sampling rate, finite values, and non-trivial signal envelopes."""
        errors: list[str] = []
        sim_request = scenario.to_simulation_request()
        try:
            self.waveform_validator.validate(sim_request, result)
        except SimulationValidationError as exc:
            errors.append(exc.message)
            return False, errors

        channels = result.channel_dict()
        if tuple(channels.keys()) != CHANNEL_NAMES:
            errors.append("Missing or misordered six-channel waveform keys.")

        for ch_name, arr in channels.items():
            if float(np.max(np.abs(arr))) <= 0.0:
                errors.append(f"Channel '{ch_name}' is identically zero.")

        return len(errors) == 0, errors

    def validate_labels(
        self,
        scenario: FaultScenario,
        result: SimulationResult,
    ) -> tuple[bool, list[str]]:
        """Verify scenario ground-truth labels match simulation metadata and operating rules."""
        errors: list[str] = []
        label = scenario.label
        meta = result.metadata

        if meta.operating_class != label.operating_class:
            errors.append(
                f"Metadata operating_class ({meta.operating_class.value}) does not match "
                f"scenario label ({label.operating_class.value})."
            )
        if tuple(meta.fault_phases) != label.fault_phases:
            errors.append(
                f"Metadata fault_phases ({meta.fault_phases}) do not match "
                f"scenario label ({list(label.fault_phases)})."
            )

        if label.operating_class == OperatingClass.HEALTHY:
            if label.fault_location_km is not None or meta.fault_location_km is not None:
                errors.append("HEALTHY sample must have null fault_location_km.")
            if label.fault_resistance_ohm is not None or meta.fault_resistance_ohm is not None:
                errors.append("HEALTHY sample must have null fault_resistance_ohm.")
            if label.is_faulted:
                errors.append("HEALTHY sample must have is_faulted=False.")
        else:
            if label.fault_location_km is None or meta.fault_location_km is None:
                errors.append("Faulted sample is missing fault_location_km.")
            else:
                if not (0.0 < label.fault_location_km < scenario.cable_parameters.length_km):
                    errors.append("Faulted sample fault_location_km is outside cable length.")
                if not math.isclose(label.fault_location_km, meta.fault_location_km, rel_tol=1e-6, abs_tol=1e-6):
                    errors.append("Metadata fault_location_km disagrees with scenario label.")

            if label.fault_resistance_ohm is None or meta.fault_resistance_ohm is None:
                errors.append("Faulted sample is missing fault_resistance_ohm.")
            elif not math.isclose(
                label.fault_resistance_ohm, meta.fault_resistance_ohm, rel_tol=1e-6, abs_tol=1e-6
            ):
                errors.append("Metadata fault_resistance_ohm disagrees with scenario label.")

        return len(errors) == 0, errors

    def validate_sample(
        self,
        scenario: FaultScenario,
        result: SimulationResult,
    ) -> tuple[bool, list[str]]:
        """Run both waveform and label validation and collect all rejection reasons."""
        wf_ok, wf_errors = self.validate_waveforms(scenario, result)
        lbl_ok, lbl_errors = self.validate_labels(scenario, result)
        all_errors = [*wf_errors, *lbl_errors]
        return (wf_ok and lbl_ok), all_errors
