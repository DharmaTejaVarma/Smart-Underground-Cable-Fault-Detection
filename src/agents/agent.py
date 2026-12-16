"""LangGraph-orchestrated AI synthetic dataset generation agent and standalone tools."""

from __future__ import annotations

import math
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.agents.dataset_manager import DatasetManager
from src.agents.planner import DatasetGenerationPlanner
from src.agents.request_parser import NaturalLanguageRequestParser
from src.agents.scenario_generator import ScenarioGeneratorController
from src.agents.simulation_controller import SimulationController
from src.agents.state import (
    AgentProgressSnapshot,
    AgentWorkflowState,
    DatasetGenerationReport,
    ExecutionPlan,
    JobStatus,
    ParsedDatasetRequest,
    SimulationAttemptRecord,
)
from src.agents.validation_agent import ValidationAgent
from src.core.config import AppSettings, get_settings
from src.core.exceptions import ConflictError
from src.core.logging import get_logger
from src.dataset.batch_generator import BatchScenarioConfig, ScenarioBatchGenerator
from src.dataset.scenario_builder import FaultScenario
from src.simulation.base import BaseSimulationEngine, SimulationResult

logger = get_logger("agents.agent")


# ==============================================================================
# Standalone Agent Tools (100% independent of any LLM)
# ==============================================================================


def validate_configuration(
    config_payload: dict[str, Any] | BatchScenarioConfig,
    *,
    settings: AppSettings | None = None,
) -> dict[str, Any]:
    """Tool 1: Validate dataset batch & simulation configuration against physical constraints."""
    controller = ScenarioGeneratorController(settings)
    return controller.validate_configuration(config_payload)


def generate_scenarios(
    config_payload: dict[str, Any] | BatchScenarioConfig,
    *,
    output_dir: Path | None = None,
    settings: AppSettings | None = None,
) -> dict[str, Any]:
    """Tool 2: Generate reproducible fault/healthy scenarios and save manifest files."""
    cfg = (
        config_payload
        if isinstance(config_payload, BatchScenarioConfig)
        else BatchScenarioConfig.model_validate(config_payload)
    )
    controller = ScenarioGeneratorController(settings)
    batch, artifacts = controller.generate(cfg, output_dir=output_dir)
    return {
        "batch_id": batch.batch_id,
        "total_scenarios": len(batch.scenarios),
        "summary": batch.summary.model_dump(mode="json"),
        "artifacts": artifacts.model_dump(mode="json"),
    }


def execute_simulation(
    scenario: FaultScenario | dict[str, Any],
    *,
    controller: SimulationController | None = None,
    max_retries: int = 2,
    validation_agent: ValidationAgent | None = None,
    settings: AppSettings | None = None,
) -> tuple[SimulationResult | None, SimulationAttemptRecord]:
    """Tool 3: Execute electrical simulation for one scenario with retries and validation."""
    sc = scenario if isinstance(scenario, FaultScenario) else FaultScenario.model_validate(scenario)
    ctrl = controller or SimulationController(settings)
    val_agent = validation_agent or ValidationAgent()
    return ctrl.execute_scenario(
        sc,
        max_retries=max_retries,
        post_validate_fn=val_agent.validate_sample,
    )


def validate_waveforms(
    scenario: FaultScenario | dict[str, Any],
    result: SimulationResult,
    *,
    validation_agent: ValidationAgent | None = None,
) -> tuple[bool, list[str]]:
    """Tool 4: Validate six-channel simulation waveforms (dimensions, fs, finite values)."""
    sc = scenario if isinstance(scenario, FaultScenario) else FaultScenario.model_validate(scenario)
    val_agent = validation_agent or ValidationAgent()
    return val_agent.validate_waveforms(sc, result)


def validate_labels(
    scenario: FaultScenario | dict[str, Any],
    result: SimulationResult,
    *,
    validation_agent: ValidationAgent | None = None,
) -> tuple[bool, list[str]]:
    """Tool 5: Validate ground-truth operating class, phase mask, and fault distance labels."""
    sc = scenario if isinstance(scenario, FaultScenario) else FaultScenario.model_validate(scenario)
    val_agent = validation_agent or ValidationAgent()
    return val_agent.validate_labels(sc, result)


def save_dataset(
    *,
    job_id: str,
    dataset_name: str,
    accepted_records: list[dict[str, Any]],
    rejected_records: list[dict[str, Any]],
    scenarios_by_id: dict[str, FaultScenario],
    dataset_manager: DatasetManager | None = None,
    output_dir: Path | None = None,
    db_session: Session | None = None,
    settings: AppSettings | None = None,
) -> dict[str, Any]:
    """Tool 6: Consolidate and persist accepted samples and manifests."""
    manager = dataset_manager or DatasetManager(settings)
    return manager.save_dataset(
        job_id=job_id,
        dataset_name=dataset_name,
        accepted_records=accepted_records,
        rejected_records=rejected_records,
        scenarios_by_id=scenarios_by_id,
        output_dir=output_dir,
        db_session=db_session,
    )


def generate_report(
    state: AgentWorkflowState,
    *,
    dataset_manager: DatasetManager | None = None,
    settings: AppSettings | None = None,
) -> DatasetGenerationReport:
    """Tool 7: Generate structured progress, acceptance, and rejection report."""
    manager = dataset_manager or DatasetManager(settings)
    return manager.generate_report(state)


AGENT_TOOLS: dict[str, Any] = {
    "validate_configuration": validate_configuration,
    "generate_scenarios": generate_scenarios,
    "execute_simulation": execute_simulation,
    "validate_waveforms": validate_waveforms,
    "validate_labels": validate_labels,
    "save_dataset": save_dataset,
    "generate_report": generate_report,
}


# ==============================================================================
# Agent Output & LangGraph Orchestrator
# ==============================================================================


class AgentExecutionOutput(BaseModel):
    """Structured response returned by DatasetGenerationAgent.run() / resume()."""

    job_id: str
    status: JobStatus
    progress: AgentProgressSnapshot
    clarification_questions: list[str] = Field(default_factory=list)
    plan: ExecutionPlan | None = None
    report: DatasetGenerationReport | None = None
    errors: list[str] = Field(default_factory=list)
    event_log: list[str] = Field(default_factory=list)


class DatasetGenerationAgent:
    """LangGraph-powered orchestrator managing natural-language dataset generation jobs."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        *,
        jobs_root_dir: Path | None = None,
        parser: NaturalLanguageRequestParser | None = None,
        planner: DatasetGenerationPlanner | None = None,
        validation_agent: ValidationAgent | None = None,
        python_engine_override: BaseSimulationEngine | None = None,
        matlab_engine_override: BaseSimulationEngine | None = None,
        recursion_slice_limit: int | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.parser = parser or NaturalLanguageRequestParser()
        self.planner = planner or DatasetGenerationPlanner(self.settings)
        self.validation_agent = validation_agent or ValidationAgent()
        self.dataset_manager = DatasetManager(self.settings, jobs_root_dir=jobs_root_dir)
        self.python_engine_override = python_engine_override
        self.matlab_engine_override = matlab_engine_override
        self.recursion_slice_limit = recursion_slice_limit
        self._active_db_session: Session | None = None
        self._cancel_check: Callable[[], bool] | None = None
        self._graph = self._compile_graph()

    def _compile_graph(self) -> Any:
        workflow = StateGraph(AgentWorkflowState)

        workflow.add_node("parse_request", self._node_parse_request)
        workflow.add_node("await_clarification", self._node_await_clarification)
        workflow.add_node("plan_and_validate", self._node_plan_and_validate)
        workflow.add_node("generate_scenarios_node", self._node_generate_scenarios)
        workflow.add_node("simulate_chunk", self._node_simulate_chunk)
        workflow.add_node("pause_job", self._node_pause_job)
        workflow.add_node("cancel_job", self._node_cancel_job)
        workflow.add_node("save_and_report", self._node_save_and_report)
        workflow.add_node("finalize_failure", self._node_finalize_failure)

        workflow.set_entry_point("parse_request")
        workflow.add_conditional_edges(
            "parse_request",
            self._route_after_parse,
            {
                "await_clarification": "await_clarification",
                "plan_and_validate": "plan_and_validate",
            },
        )
        workflow.add_edge("await_clarification", END)

        workflow.add_conditional_edges(
            "plan_and_validate",
            self._route_after_validate,
            {
                "finalize_failure": "finalize_failure",
                "simulate_chunk": "simulate_chunk",
                "generate_scenarios_node": "generate_scenarios_node",
            },
        )
        workflow.add_edge("generate_scenarios_node", "simulate_chunk")
        workflow.add_conditional_edges(
            "simulate_chunk",
            self._route_after_chunk,
            {
                "pause_job": "pause_job",
                "cancel_job": "cancel_job",
                "simulate_chunk": "simulate_chunk",
                "save_and_report": "save_and_report",
            },
        )
        workflow.add_edge("pause_job", END)
        workflow.add_edge("cancel_job", END)
        workflow.add_edge("save_and_report", END)
        workflow.add_edge("finalize_failure", END)

        return workflow.compile()

    def _append_log(self, state: AgentWorkflowState, msg: str) -> list[str]:
        logs = list(state.get("event_log") or [])
        logs.append(msg)
        return logs

    def _node_parse_request(self, state: AgentWorkflowState) -> dict[str, Any]:
        # When resuming from PAUSED or continuing a checkpoint slice with scenarios on disk, keep plan/scenarios.
        if (
            state.get("status") in (JobStatus.PAUSED.value, JobStatus.RUNNING.value)
            and state.get("scenarios_json_path")
            and Path(state["scenarios_json_path"]).exists()
            and state.get("plan")
        ):
            return {
                "current_stage": "resuming_simulation",
                "event_log": self._append_log(
                    state, f"Continuing job {state['job_id']} from checkpoint."
                ),
            }

        parsed = self.parser.parse(
            state["raw_prompt"],
            clarifications=state.get("clarifications"),
        )
        resolved_name = parsed.dataset_name or state.get("dataset_name") or f"dataset_{state['job_id']}"
        adapter = state.get("adapter") or parsed.adapter
        return {
            "parsed_request": parsed.model_dump(mode="json"),
            "clarification_questions": list(parsed.clarification_questions),
            "dataset_name": resolved_name,
            "adapter": adapter,
            "status": JobStatus.PARSING.value,
            "current_stage": "parsed_request",
            "event_log": self._append_log(
                state,
                f"Parsed request (samples={parsed.total_samples}, "
                f"classes={[c.value for c in parsed.operating_classes]}, "
                f"missing={parsed.missing_essential_fields}).",
            ),
        }

    def _route_after_parse(self, state: AgentWorkflowState) -> str:
        if state.get("clarification_questions"):
            return "await_clarification"
        return "plan_and_validate"

    def _node_await_clarification(self, state: AgentWorkflowState) -> dict[str, Any]:
        updated: AgentWorkflowState = {
            **state,
            "status": JobStatus.AWAITING_INPUT.value,
            "current_stage": "awaiting_clarification",
            "event_log": self._append_log(
                state,
                f"Paused awaiting missing configuration: {state.get('clarification_questions')}",
            ),
        }
        self.dataset_manager.save_checkpoint(updated)
        return {
            "status": updated["status"],
            "current_stage": updated["current_stage"],
            "event_log": updated["event_log"],
        }

    def _node_plan_and_validate(self, state: AgentWorkflowState) -> dict[str, Any]:
        if (
            state.get("scenarios_json_path")
            and Path(state["scenarios_json_path"]).exists()
            and state.get("plan")
        ):
            return {
                "status": JobStatus.RUNNING.value,
                "current_stage": "resuming_scenarios",
            }

        parsed = ParsedDatasetRequest.model_validate(state["parsed_request"])
        plan = self.planner.create_plan(
            job_id=state["job_id"],
            parsed=parsed,
            dataset_name=state.get("dataset_name"),
            max_retries_per_scenario=int(state.get("max_retries", 2)),
            chunk_size=int(state.get("chunk_size", 25)),
        )

        if not plan.can_execute or plan.batch_config is None:
            errors = list(plan.validation_errors or ["Planning failed."])
            return {
                "plan": plan.model_dump(mode="json"),
                "errors": errors,
                "status": JobStatus.FAILED.value,
                "current_stage": "planning_failed",
                "event_log": self._append_log(state, f"Planning validation failed: {errors}"),
            }

        val_result = validate_configuration(plan.batch_config, settings=self.settings)
        if not val_result["valid"]:
            return {
                "plan": plan.model_dump(mode="json"),
                "errors": list(val_result["errors"]),
                "status": JobStatus.FAILED.value,
                "current_stage": "configuration_validation_failed",
                "event_log": self._append_log(
                    state, f"Configuration validation failed: {val_result['errors']}"
                ),
            }

        updated: AgentWorkflowState = {
            **state,
            "plan": plan.model_dump(mode="json"),
            "batch_config": val_result["config"],
            "status": JobStatus.VALIDATED.value,
            "current_stage": "configuration_validated",
            "event_log": self._append_log(
                state, "Configuration validated via validate_configuration tool."
            ),
        }
        self.dataset_manager.save_checkpoint(updated)
        return {
            "plan": updated["plan"],
            "batch_config": updated["batch_config"],
            "status": updated["status"],
            "current_stage": updated["current_stage"],
            "event_log": updated["event_log"],
        }

    def _route_after_validate(self, state: AgentWorkflowState) -> str:
        if state.get("status") == JobStatus.FAILED.value:
            return "finalize_failure"
        if state.get("scenarios_json_path") and Path(state["scenarios_json_path"]).exists():
            return "simulate_chunk"
        return "generate_scenarios_node"

    def _node_generate_scenarios(self, state: AgentWorkflowState) -> dict[str, Any]:
        job_scenarios_dir = self.dataset_manager.job_dir(state["job_id"]) / "scenarios"
        gen_result = generate_scenarios(
            state["batch_config"],
            output_dir=job_scenarios_dir,
            settings=self.settings,
        )
        scenarios_json = gen_result["artifacts"]["scenarios_json_path"]
        updated: AgentWorkflowState = {
            **state,
            "batch_id": gen_result["batch_id"],
            "scenarios_json_path": scenarios_json,
            "total_scenarios": int(gen_result["total_scenarios"]),
            "processed_indices": [],
            "accepted_records": [],
            "rejected_records": [],
            "total_retries": 0,
            "status": JobStatus.RUNNING.value,
            "current_stage": "scenarios_generated",
            "event_log": self._append_log(
                state,
                f"Generated {gen_result['total_scenarios']} scenarios "
                f"(batch_id={gen_result['batch_id']}).",
            ),
        }
        self.dataset_manager.save_checkpoint(updated)
        return {
            "batch_id": updated["batch_id"],
            "scenarios_json_path": updated["scenarios_json_path"],
            "total_scenarios": updated["total_scenarios"],
            "processed_indices": updated["processed_indices"],
            "accepted_records": updated["accepted_records"],
            "rejected_records": updated["rejected_records"],
            "total_retries": updated["total_retries"],
            "status": updated["status"],
            "current_stage": updated["current_stage"],
            "event_log": updated["event_log"],
        }

    def _node_simulate_chunk(self, state: AgentWorkflowState) -> dict[str, Any]:
        _summary, scenarios = ScenarioBatchGenerator.load_scenarios_json(
            Path(state["scenarios_json_path"])
        )
        processed = list(state.get("processed_indices") or [])
        processed_set = set(processed)
        remaining = [idx for idx in range(len(scenarios)) if idx not in processed_set]

        chunk_size = max(1, int(state.get("chunk_size", 25)))
        chunk_indices = remaining[:chunk_size]
        max_retries = max(0, int(state.get("max_retries", 2)))

        controller = SimulationController(
            self.settings,
            python_engine_override=self.python_engine_override,
            matlab_engine_override=self.matlab_engine_override,
            adapter=state.get("adapter"),
        )

        accepted = list(state.get("accepted_records") or [])
        rejected = list(state.get("rejected_records") or [])
        total_retries = int(state.get("total_retries", 0))
        cancelled = False

        for idx in chunk_indices:
            if (self._cancel_check is not None and self._cancel_check()) or self._is_cancel_flagged(
                state["job_id"]
            ):
                cancelled = True
                break
            scenario = scenarios[idx]
            result, attempt_record = execute_simulation(
                scenario,
                controller=controller,
                max_retries=max_retries,
                validation_agent=self.validation_agent,
                settings=self.settings,
            )
            total_retries += max(0, attempt_record.attempts - 1)
            if attempt_record.accepted and result is not None:
                self.dataset_manager.save_accepted_sample(state["job_id"], scenario, result)
                accepted.append(attempt_record.model_dump(mode="json"))
            else:
                rejected.append(attempt_record.model_dump(mode="json"))
            processed.append(idx)

        chunks_run = int(state.get("chunks_executed_this_run", 0)) + 1
        updated: AgentWorkflowState = {
            **state,
            "processed_indices": processed,
            "accepted_records": accepted,
            "rejected_records": rejected,
            "total_retries": total_retries,
            "chunks_executed_this_run": chunks_run,
            "cancel_requested": cancelled or bool(state.get("cancel_requested", False)),
            "status": JobStatus.RUNNING.value,
            "current_stage": f"simulated_{len(processed)}_of_{len(scenarios)}",
            "event_log": self._append_log(
                state,
                f"Chunk {chunks_run}: processed {len(processed)}/{len(scenarios)} scenarios "
                f"(accepted={len(accepted)}, rejected={len(rejected)}, retries={total_retries}).",
            ),
        }
        self.dataset_manager.save_checkpoint(updated)
        return {
            "processed_indices": processed,
            "accepted_records": accepted,
            "rejected_records": rejected,
            "total_retries": total_retries,
            "chunks_executed_this_run": chunks_run,
            "cancel_requested": updated["cancel_requested"],
            "status": updated["status"],
            "current_stage": updated["current_stage"],
            "event_log": updated["event_log"],
        }

    def _is_cancel_flagged(self, job_id: str) -> bool:
        try:
            ckpt = self.dataset_manager.load_checkpoint(job_id)
            return bool(ckpt.get("cancel_requested", False))
        except Exception:
            return False

    def _route_after_chunk(self, state: AgentWorkflowState) -> str:
        if state.get("cancel_requested") or (
            self._cancel_check is not None and self._cancel_check()
        ):
            return "cancel_job"
        total_scenarios = int(state.get("total_scenarios", 0))
        processed_count = len(state.get("processed_indices") or [])
        remaining = total_scenarios - processed_count
        max_chunks = state.get("max_chunks_per_run")
        chunks_run = int(state.get("chunks_executed_this_run", 0))

        if remaining > 0 and max_chunks is not None and chunks_run >= max_chunks:
            return "pause_job"
        if remaining > 0:
            return "simulate_chunk"
        return "save_and_report"

    def _node_cancel_job(self, state: AgentWorkflowState) -> dict[str, Any]:
        cancelled_state: AgentWorkflowState = {
            **state,
            "cancel_requested": True,
            "status": JobStatus.CANCELLED.value,
            "current_stage": "cancelled_safely",
            "warnings": [
                *list(state.get("warnings") or []),
                "Job was cancelled safely at scenario/chunk boundary.",
            ],
            "event_log": self._append_log(
                state,
                f"Job {state['job_id']} safely cancelled after "
                f"{len(state.get('processed_indices') or [])}/{state.get('total_scenarios', 0)} scenarios.",
            ),
        }
        report = generate_report(
            cancelled_state,
            dataset_manager=self.dataset_manager,
            settings=self.settings,
        )
        cancelled_state["report"] = report.model_dump(mode="json")
        self.dataset_manager.save_checkpoint(cancelled_state)
        return {
            "status": cancelled_state["status"],
            "current_stage": cancelled_state["current_stage"],
            "warnings": cancelled_state["warnings"],
            "report": cancelled_state["report"],
            "event_log": cancelled_state["event_log"],
        }

    def _node_pause_job(self, state: AgentWorkflowState) -> dict[str, Any]:
        updated: AgentWorkflowState = {
            **state,
            "status": JobStatus.PAUSED.value,
            "current_stage": "paused_resumable",
            "event_log": self._append_log(
                state,
                f"Paused job {state['job_id']} after {len(state.get('processed_indices') or [])}"
                f"/{state.get('total_scenarios', 0)} scenarios.",
            ),
        }
        self.dataset_manager.save_checkpoint(updated)
        return {
            "status": updated["status"],
            "current_stage": updated["current_stage"],
            "event_log": updated["event_log"],
        }

    def _node_save_and_report(self, state: AgentWorkflowState) -> dict[str, Any]:
        accepted = list(state.get("accepted_records") or [])
        rejected = list(state.get("rejected_records") or [])
        errors = list(state.get("errors") or [])
        warnings = list(state.get("warnings") or [])

        saved_paths: dict[str, Any] | None = None
        if len(accepted) == 0:
            final_status = JobStatus.FAILED
            errors.append(
                "All simulation scenarios failed or were rejected; zero samples accepted."
            )
            stage = "failed_all_rejected"
        else:
            _summary, scenarios = ScenarioBatchGenerator.load_scenarios_json(
                Path(state["scenarios_json_path"])
            )
            scenarios_by_id = {sc.scenario_id: sc for sc in scenarios}
            saved_paths = save_dataset(
                job_id=state["job_id"],
                dataset_name=state.get("dataset_name") or f"dataset_{state['job_id']}",
                accepted_records=accepted,
                rejected_records=rejected,
                scenarios_by_id=scenarios_by_id,
                dataset_manager=self.dataset_manager,
                db_session=self._active_db_session if state.get("persist_to_db", True) else None,
                settings=self.settings,
            )
            if rejected:
                final_status = JobStatus.COMPLETED_WITH_WARNINGS
                warnings.append(
                    f"{len(rejected)} scenario(s) rejected after retries and excluded from dataset."
                )
                stage = "completed_with_rejections"
            else:
                final_status = JobStatus.COMPLETED
                stage = "completed"

        final_state: AgentWorkflowState = {
            **state,
            "status": final_status.value,
            "current_stage": stage,
            "saved_dataset_paths": saved_paths,
            "errors": errors,
            "warnings": warnings,
            "event_log": self._append_log(
                state,
                f"Finished job {state['job_id']} with status={final_status.value} "
                f"(accepted={len(accepted)}, rejected={len(rejected)}).",
            ),
        }
        report = generate_report(
            final_state,
            dataset_manager=self.dataset_manager,
            settings=self.settings,
        )
        final_state["report"] = report.model_dump(mode="json")
        self.dataset_manager.save_checkpoint(final_state)

        return {
            "status": final_state["status"],
            "current_stage": final_state["current_stage"],
            "saved_dataset_paths": saved_paths,
            "errors": errors,
            "warnings": warnings,
            "report": final_state["report"],
            "event_log": final_state["event_log"],
        }

    def _node_finalize_failure(self, state: AgentWorkflowState) -> dict[str, Any]:
        failed_state: AgentWorkflowState = {
            **state,
            "status": JobStatus.FAILED.value,
            "current_stage": state.get("current_stage") or "failed",
        }
        report = generate_report(
            failed_state,
            dataset_manager=self.dataset_manager,
            settings=self.settings,
        )
        failed_state["report"] = report.model_dump(mode="json")
        self.dataset_manager.save_checkpoint(failed_state)
        return {
            "status": failed_state["status"],
            "current_stage": failed_state["current_stage"],
            "report": failed_state["report"],
        }

    def _build_output(self, final_state: AgentWorkflowState) -> AgentExecutionOutput:
        progress = self.dataset_manager.build_progress_snapshot(final_state)
        plan = (
            ExecutionPlan.model_validate(final_state["plan"])
            if final_state.get("plan")
            else None
        )
        report = (
            DatasetGenerationReport.model_validate(final_state["report"])
            if final_state.get("report")
            else None
        )
        return AgentExecutionOutput(
            job_id=final_state["job_id"],
            status=JobStatus(final_state.get("status", JobStatus.FAILED.value)),
            progress=progress,
            clarification_questions=list(final_state.get("clarification_questions") or []),
            plan=plan,
            report=report,
            errors=list(final_state.get("errors") or []),
            event_log=list(final_state.get("event_log") or []),
        )

    def _resolve_total_sample_hint(self, state: AgentWorkflowState) -> int:
        """Determine total target scenarios upfront before invoking LangGraph."""
        parsed_req = state.get("parsed_request") or {}
        if parsed_req.get("total_samples"):
            return max(1, int(parsed_req["total_samples"]))
        if state.get("total_scenarios"):
            return max(1, int(state["total_scenarios"]))
        clar = state.get("clarifications")
        if isinstance(clar, dict) and clar.get("total_samples"):
            return max(1, int(clar["total_samples"]))
        raw_prompt = str(state.get("raw_prompt") or "").strip()
        if raw_prompt:
            try:
                parsed_hint = self.parser.parse(raw_prompt, clarifications=clar)
                if parsed_hint.total_samples:
                    return max(1, int(parsed_hint.total_samples))
            except Exception:
                pass
        return 1000

    def _estimate_recursion_limit(self, state: AgentWorkflowState) -> int:
        """Compute generous LangGraph recursion limit per invocation slice."""
        if self.recursion_slice_limit is not None:
            return max(5, int(self.recursion_slice_limit))
        total_hint = self._resolve_total_sample_hint(state)
        processed = len(state.get("processed_indices") or [])
        remaining_hint = max(1, total_hint - processed)
        chunk_size = max(1, int(state.get("chunk_size", 25)))
        needed_steps = math.ceil(remaining_hint / chunk_size) + 64
        # Keep per-invocation budget generous while safely bounded; auto-continuation covers arbitrary scale.
        return max(2000, min(100_000, needed_steps * 2))

    def _mark_checkpoint_failed(self, job_id: str, reason: str) -> None:
        """Persist terminal FAILED state to disk checkpoint if one exists."""
        try:
            ckpt = self.dataset_manager.load_checkpoint(job_id)
        except Exception:
            return
        errors = list(ckpt.get("errors") or [])
        if reason and reason not in errors:
            errors.append(reason)
        ckpt["status"] = JobStatus.FAILED.value
        ckpt["current_stage"] = "failed"
        ckpt["errors"] = errors
        self.dataset_manager.save_checkpoint(ckpt)

    def _invoke_graph(
        self,
        initial_state: AgentWorkflowState,
        *,
        db_session: Session | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> AgentExecutionOutput:
        self._active_db_session = db_session
        self._cancel_check = cancel_check
        current_state: AgentWorkflowState = initial_state
        max_chunks = initial_state.get("max_chunks_per_run")
        job_id = str(initial_state["job_id"])

        try:
            while True:
                prev_processed = len(current_state.get("processed_indices") or [])
                prev_stage = str(current_state.get("current_stage") or "")
                recursion_limit = self._estimate_recursion_limit(current_state)
                try:
                    final_state = self._graph.invoke(
                        current_state,
                        config={"recursion_limit": recursion_limit},
                    )
                    break
                except GraphRecursionError as exc:
                    try:
                        ckpt = self.dataset_manager.load_checkpoint(job_id)
                    except Exception:
                        raise exc

                    if cancel_check is not None and cancel_check():
                        cancel_patch = self._node_cancel_job(ckpt)
                        final_state = {**ckpt, **cancel_patch}
                        break

                    new_processed = len(ckpt.get("processed_indices") or [])
                    new_stage = str(ckpt.get("current_stage") or "")
                    made_progress = new_processed > prev_processed or (
                        bool(ckpt.get("scenarios_json_path")) and new_stage != prev_stage
                    )
                    can_continue = (
                        max_chunks is None
                        and made_progress
                        and ckpt.get("status") == JobStatus.RUNNING.value
                    )
                    if can_continue:
                        ckpt["chunks_executed_this_run"] = 0
                        ckpt["max_chunks_per_run"] = None
                        current_state = ckpt
                        continue

                    raise
        except Exception as exc:
            self._mark_checkpoint_failed(job_id, str(exc))
            raise
        finally:
            self._active_db_session = None
            self._cancel_check = None
        return self._build_output(final_state)

    def run(
        self,
        prompt: str,
        *,
        job_id: str | None = None,
        clarifications: dict[str, Any] | str | None = None,
        dataset_name: str | None = None,
        adapter: Literal["auto", "python", "matlab"] | None = None,
        max_retries: int = 2,
        chunk_size: int = 25,
        max_chunks_per_run: int | None = None,
        persist_to_db: bool = True,
        db_session: Session | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> AgentExecutionOutput:
        """Start a new natural-language dataset generation job."""
        resolved_job_id = job_id or f"job-{uuid.uuid4().hex[:12]}"
        initial_state: AgentWorkflowState = {
            "job_id": resolved_job_id,
            "raw_prompt": prompt,
            "clarifications": clarifications,
            "dataset_name": dataset_name or f"dataset_{resolved_job_id}",
            "adapter": adapter,
            "max_retries": max_retries,
            "chunk_size": chunk_size,
            "max_chunks_per_run": max_chunks_per_run,
            "chunks_executed_this_run": 0,
            "cancel_requested": False,
            "persist_to_db": persist_to_db,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": JobStatus.PENDING.value,
            "current_stage": "init",
            "errors": [],
            "warnings": [],
            "event_log": [],
        }
        return self._invoke_graph(
            initial_state,
            db_session=db_session,
            cancel_check=cancel_check,
        )

    def resume(
        self,
        job_id: str,
        *,
        clarifications: dict[str, Any] | str | None = None,
        max_chunks_per_run: int | None = None,
        db_session: Session | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> AgentExecutionOutput:
        """Resume an AWAITING_INPUT or PAUSED dataset generation job from its checkpoint."""
        checkpoint = self.dataset_manager.load_checkpoint(job_id)
        current_status = JobStatus(checkpoint.get("status", JobStatus.PENDING.value))
        if current_status not in (JobStatus.AWAITING_INPUT, JobStatus.PAUSED):
            raise ConflictError(
                f"Job '{job_id}' cannot be resumed from status '{current_status.value}'.",
                details={"job_id": job_id, "status": current_status.value},
            )
        checkpoint["chunks_executed_this_run"] = 0
        checkpoint["max_chunks_per_run"] = max_chunks_per_run
        checkpoint["cancel_requested"] = False
        if clarifications is not None:
            checkpoint["clarifications"] = clarifications
        return self._invoke_graph(
            checkpoint,
            db_session=db_session,
            cancel_check=cancel_check,
        )

    def cancel_job(self, job_id: str) -> AgentProgressSnapshot:
        """Safely flag a job for cancellation or cancel paused/awaiting jobs immediately."""
        ckpt = self.dataset_manager.load_checkpoint(job_id)
        current_status = JobStatus(ckpt.get("status", JobStatus.PENDING.value))
        if current_status in (
            JobStatus.COMPLETED,
            JobStatus.COMPLETED_WITH_WARNINGS,
            JobStatus.CANCELLED,
            JobStatus.FAILED,
        ):
            raise ConflictError(
                f"Job '{job_id}' cannot be cancelled from terminal status '{current_status.value}'.",
                details={"job_id": job_id, "status": current_status.value},
            )

        ckpt["cancel_requested"] = True
        if current_status in (
            JobStatus.PENDING,
            JobStatus.PARSING,
            JobStatus.AWAITING_INPUT,
            JobStatus.PLANNED,
            JobStatus.VALIDATED,
            JobStatus.PAUSED,
        ):
            ckpt["status"] = JobStatus.CANCELLED.value
            ckpt["current_stage"] = "cancelled_safely"
            ckpt["event_log"] = self._append_log(ckpt, f"Job {job_id} safely cancelled.")
            report = generate_report(
                ckpt,
                dataset_manager=self.dataset_manager,
                settings=self.settings,
            )
            ckpt["report"] = report.model_dump(mode="json")
        self.dataset_manager.save_checkpoint(ckpt)
        return self.dataset_manager.build_progress_snapshot(ckpt)

    def get_job_report(self, job_id: str) -> DatasetGenerationReport:
        """Return persisted DatasetGenerationReport for a completed/cancelled/failed job."""
        ckpt = self.dataset_manager.load_checkpoint(job_id)
        rep_raw = ckpt.get("report")
        if rep_raw is None:
            current_status = ckpt.get("status", JobStatus.PENDING.value)
            raise ConflictError(
                f"Report not yet available for job '{job_id}' (status={current_status}).",
                details={"job_id": job_id, "status": current_status},
            )
        return DatasetGenerationReport.model_validate(rep_raw)

    def get_job_status(self, job_id: str) -> AgentProgressSnapshot:
        """Return live/persisted progress snapshot for a job ID."""
        return self.dataset_manager.get_progress(job_id)

    def list_jobs(self) -> list[AgentProgressSnapshot]:
        """List all persisted agent dataset generation jobs."""
        return self.dataset_manager.list_jobs()
