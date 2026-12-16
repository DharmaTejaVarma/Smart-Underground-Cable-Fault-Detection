"""Simulation execution controller with configurable retries and failure tracking."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from src.agents.state import SimulationAttemptRecord
from src.core.config import AppSettings, get_settings
from src.core.logging import get_logger
from src.dataset.scenario_builder import FaultScenario
from src.simulation.base import BaseSimulationEngine, SimulationResult
from src.simulation.runner import SimulationService
from src.simulation.validator import SimulationValidator

logger = get_logger("agents.simulation_controller")


class SimulationController:
    """Executes scenarios through the Phase 2 simulation engine with bounded retries."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        *,
        simulation_service: SimulationService | None = None,
        python_engine_override: BaseSimulationEngine | None = None,
        matlab_engine_override: BaseSimulationEngine | None = None,
        adapter: Literal["auto", "python", "matlab"] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.adapter = adapter
        if simulation_service is not None:
            self.simulation_service = simulation_service
        else:
            self.simulation_service = SimulationService(
                self.settings,
                python_engine=python_engine_override,
                matlab_engine=matlab_engine_override,
                validator=SimulationValidator(),
            )

    def execute_scenario(
        self,
        scenario: FaultScenario,
        *,
        max_retries: int = 2,
        post_validate_fn: Callable[[FaultScenario, SimulationResult], tuple[bool, list[str]]]
        | None = None,
    ) -> tuple[SimulationResult | None, SimulationAttemptRecord]:
        """Run one scenario with up to max_retries retries; never fabricates results on failure."""
        sim_request = scenario.to_simulation_request()
        failure_reasons: list[str] = []
        attempts = 0
        max_attempts = 1 + max(0, max_retries)

        while attempts < max_attempts:
            attempts += 1
            try:
                result, _cfg_path = self.simulation_service.run_simulation(
                    sim_request,
                    adapter=self.adapter,
                    save_config=False,
                )
                if post_validate_fn is not None:
                    is_valid, val_errors = post_validate_fn(scenario, result)
                    if not is_valid:
                        reason = f"Attempt {attempts} validation failed: {'; '.join(val_errors)}"
                        failure_reasons.append(reason)
                        logger.warning(
                            "Scenario %s failed validation on attempt %d/%d: %s",
                            scenario.scenario_id,
                            attempts,
                            max_attempts,
                            val_errors,
                        )
                        continue

                record = SimulationAttemptRecord(
                    scenario_id=scenario.scenario_id,
                    scenario_index=scenario.scenario_index,
                    operating_class=scenario.label.operating_class.value,
                    attempts=attempts,
                    accepted=True,
                    status="ACCEPTED",
                    backend_name=result.metadata.backend_name,
                    waveform_shape=list(result.to_array().shape),
                    failure_reasons=failure_reasons,
                )
                return result, record

            except Exception as exc:
                reason = f"Attempt {attempts} simulation error: {exc}"
                failure_reasons.append(reason)
                logger.warning(
                    "Scenario %s failed simulation on attempt %d/%d: %s",
                    scenario.scenario_id,
                    attempts,
                    max_attempts,
                    exc,
                )

        rejected_record = SimulationAttemptRecord(
            scenario_id=scenario.scenario_id,
            scenario_index=scenario.scenario_index,
            operating_class=scenario.label.operating_class.value,
            attempts=attempts,
            accepted=False,
            status="REJECTED",
            backend_name=None,
            waveform_shape=None,
            failure_reasons=failure_reasons,
        )
        return None, rejected_record
