"""Tests for Phase 4 AI Synthetic Dataset Generation Agent, tools, retries, and resume."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sqlalchemy.orm import Session

from src.agents import (
    AGENT_TOOLS,
    DatasetGenerationAgent,
    DatasetGenerationPlanner,
    JobStatus,
    NaturalLanguageRequestParser,
    ValidationAgent,
    execute_simulation,
    generate_scenarios,
    validate_configuration,
    validate_labels,
    validate_waveforms,
)
from src.core.config import AppSettings
from src.core.exceptions import ConflictError
from src.dataset import ScenarioBuilder
from src.db.repositories import DatasetRecordRepository
from src.simulation import (
    BaseSimulationEngine,
    OperatingClass,
    PythonCableSimulationEngine,
    SimulationRequest,
    SimulationResult,
)


@pytest.mark.unit
def test_seven_agent_tools_are_exposed_and_llm_independent(
    test_settings: AppSettings,
    tmp_path: Path,
) -> None:
    """All seven required tools exist and operate deterministically without any LLM."""
    expected_tools = {
        "validate_configuration",
        "generate_scenarios",
        "execute_simulation",
        "validate_waveforms",
        "validate_labels",
        "save_dataset",
        "generate_report",
    }
    assert set(AGENT_TOOLS.keys()) == expected_tools

    parser = NaturalLanguageRequestParser()
    parsed = parser.parse(
        "Generate 12 underground cable fault samples with LG, LL, LLG, LLL, High-R and Healthy classes."
    )
    plan = DatasetGenerationPlanner(test_settings).create_plan(job_id="tool-test", parsed=parsed)
    assert plan.can_execute is True and plan.batch_config is not None

    val = validate_configuration(plan.batch_config, settings=test_settings)
    assert val["valid"] is True

    gen = generate_scenarios(
        plan.batch_config, output_dir=tmp_path / "tool_scenarios", settings=test_settings
    )
    assert gen["total_scenarios"] == 12

    scenario = ScenarioBuilder().build(
        operating_class=OperatingClass.LG,
        fault_phases=("A",),
        fault_location_km=3.5,
        fault_resistance_ohm=5.0,
        inception_angle_deg=45.0,
    )
    result, record = execute_simulation(scenario, settings=test_settings)
    assert result is not None and record.accepted is True

    wf_ok, wf_errs = validate_waveforms(scenario, result)
    lbl_ok, lbl_errs = validate_labels(scenario, result)
    assert wf_ok is True and wf_errs == []
    assert lbl_ok is True and lbl_errs == []


@pytest.mark.unit
def test_nl_parser_handles_example_10k_prompt_and_varied_constraints(
    test_settings: AppSettings,
) -> None:
    """Parse multiple NL request formats including the 10,000-sample reference request."""
    parser = NaturalLanguageRequestParser()
    planner = DatasetGenerationPlanner(test_settings)

    # 1. Exact prompt from specification (10,000 samples, all 6 classes)
    prompt_10k = (
        "Generate 10,000 underground cable fault samples with LG, LL, LLG, LLL, "
        "High-R and Healthy classes. Include different distances, resistance values "
        "and loading conditions."
    )
    parsed_10k = parser.parse(prompt_10k)
    assert parsed_10k.total_samples == 10000
    assert set(parsed_10k.operating_classes) == set(OperatingClass)
    assert parsed_10k.vary_distances is True
    assert parsed_10k.vary_resistances is True
    assert parsed_10k.vary_loading is True
    assert parsed_10k.missing_essential_fields == []

    plan_10k = planner.create_plan(job_id="plan-10k", parsed=parsed_10k)
    assert plan_10k.can_execute is True
    assert plan_10k.batch_config is not None
    assert plan_10k.batch_config.total_samples == 10000

    # 2. Custom physical overrides in natural language
    prompt_custom = (
        "Create 24 scenarios for a 15 km 33 kV underground cable at 50 kHz using "
        "LG and LLG faults with distances from 1.0 to 14.0 km, resistance from 0.5 to 50 ohms, "
        "load 2 to 8 MW, inception angles 0 to 180 deg, cable parameter variations ±5%, seed 99."
    )
    parsed_custom = parser.parse(prompt_custom)
    assert parsed_custom.total_samples == 24
    assert parsed_custom.operating_classes == [OperatingClass.LG, OperatingClass.LLG]
    assert parsed_custom.cable_length_km == pytest.approx(15.0)
    assert parsed_custom.rated_voltage_kv == pytest.approx(33.0)
    assert parsed_custom.sampling_rate_hz == pytest.approx(50000.0)
    assert parsed_custom.fault_location_km_range == (1.0, 14.0)
    assert parsed_custom.fault_resistance_ohm_range == (0.5, 50.0)
    assert parsed_custom.load_power_mw_range == (2.0, 8.0)
    assert parsed_custom.inception_angle_deg_range == (0.0, 180.0)
    assert parsed_custom.vary_cable_parameters is True
    assert parsed_custom.cable_variation_pct == pytest.approx(0.05)
    assert parsed_custom.random_seed == 99

    plan_custom = planner.create_plan(job_id="plan-custom", parsed=parsed_custom)
    assert plan_custom.can_execute is True
    assert plan_custom.batch_config is not None
    assert plan_custom.batch_config.sampling_config.base_cable.length_km == pytest.approx(15.0)

    # 3. Invalid constraint (distance exceeds cable length) -> validation fails cleanly
    prompt_bad = (
        "Generate 12 scenarios for a 10 km cable with LG faults and distances from 12 to 18 km."
    )
    parsed_bad = parser.parse(prompt_bad)
    plan_bad = planner.create_plan(job_id="plan-bad", parsed=parsed_bad)
    assert plan_bad.can_execute is False
    assert len(plan_bad.validation_errors) >= 1


@pytest.mark.unit
def test_agent_asks_for_missing_config_and_resumes_after_clarification(
    test_settings: AppSettings,
    tmp_path: Path,
) -> None:
    """Missing sample count or classes pauses job with questions, then completes after user reply."""
    agent = DatasetGenerationAgent(test_settings, jobs_root_dir=tmp_path / "agent_jobs")

    out_missing_both = agent.run("Generate underground cable fault dataset")
    assert out_missing_both.status == JobStatus.AWAITING_INPUT
    assert len(out_missing_both.clarification_questions) == 2

    # Resume with structured clarification dictionary -> completes 6 scenarios
    completed = agent.resume(
        out_missing_both.job_id,
        clarifications={
            "total_samples": 6,
            "operating_classes": ["LG", "LL", "Healthy"],
            "random_seed": 17,
        },
    )
    assert completed.status == JobStatus.COMPLETED
    assert completed.report is not None
    assert completed.report.accepted_count == 6
    assert completed.report.accepted_class_distribution["LG"] == 2
    assert completed.report.accepted_class_distribution["LL"] == 2
    assert completed.report.accepted_class_distribution["HEALTHY"] == 2


@pytest.mark.integration
def test_agent_end_to_end_nl_execution_and_sqlite_registration(
    test_settings: AppSettings,
    db_session: Session,
    seeded_cable_profile,
    tmp_path: Path,
) -> None:
    """Execute complete NL workflow across all 6 classes and persist dataset + SQLite record."""
    agent = DatasetGenerationAgent(test_settings, jobs_root_dir=tmp_path / "agent_jobs")
    prompt = (
        "Generate 12 underground cable fault samples with LG, LL, LLG, LLL, High-R and "
        "Healthy classes. Include different distances, resistance values and loading conditions. seed 42."
    )

    output = agent.run(prompt, chunk_size=6, db_session=db_session)
    assert output.status == JobStatus.COMPLETED
    assert output.report is not None
    assert output.report.total_requested == 12
    assert output.report.scenarios_generated == 12
    assert output.report.accepted_count == 12
    assert output.report.rejected_count == 0
    assert output.report.accepted_class_distribution == {
        "HEALTHY": 2,
        "LG": 2,
        "LL": 2,
        "LLG": 2,
        "LLL": 2,
        "HIGH_R": 2,
    }

    paths = output.report.saved_dataset_paths
    assert paths is not None
    npz_path = Path(paths["dataset_npz_path"])
    assert npz_path.exists()
    with np.load(npz_path) as data:
        assert data["X"].shape == (12, 10000, 6)
        assert data["y_class"].shape == (12,)
        assert data["y_distance_km"].shape == (12,)
        # Two HEALTHY samples (class_index == 0) must have NaN fault distance.
        healthy_mask = data["y_class"] == 0
        assert int(np.sum(healthy_mask)) == 2
        assert np.all(np.isnan(data["y_distance_km"][healthy_mask]))
        assert not np.any(np.isnan(data["y_distance_km"][~healthy_mask]))

    # Registered in SQLite DatasetRecord table
    assert paths.get("registered_in_sqlite") is True
    assert DatasetRecordRepository(db_session).count() == 1


@pytest.mark.unit
def test_agent_retries_transient_failures_and_never_fakes_rejected_samples(
    test_settings: AppSettings,
    tmp_path: Path,
) -> None:
    """Verify retry recovery on transient errors and honest rejection when retries exhaust."""

    class _FlakyThenSuccessEngine(BaseSimulationEngine):
        def __init__(self) -> None:
            self._delegate = PythonCableSimulationEngine()
            self._calls_by_id: dict[str, int] = {}

        @property
        def backend_name(self) -> str:
            return "flaky_test_engine"

        def is_available(self) -> bool:
            return True

        def availability_details(self) -> dict[str, Any]:
            return {"backend_name": self.backend_name, "available": True}

        def get_capabilities(self) -> dict[str, Any]:
            return {"backend_name": self.backend_name}

        def run(self, request: SimulationRequest) -> SimulationResult:
            count = self._calls_by_id.get(request.simulation_id, 0) + 1
            self._calls_by_id[request.simulation_id] = count
            # Fail first attempt of first faulted scenario, succeed on retry.
            if request.operating_class != OperatingClass.HEALTHY and count == 1:
                raise RuntimeError("Transient solver convergence glitch")
            return self._delegate.run(request)

    agent_retry = DatasetGenerationAgent(
        test_settings,
        jobs_root_dir=tmp_path / "jobs_retry",
        python_engine_override=_FlakyThenSuccessEngine(),
    )
    out_retry = agent_retry.run(
        "Generate 6 samples with LG and Healthy classes",
        max_retries=2,
        persist_to_db=False,
    )
    assert out_retry.status == JobStatus.COMPLETED
    assert out_retry.report is not None
    assert out_retry.report.accepted_count == 6
    assert out_retry.report.rejected_count == 0
    assert out_retry.report.total_retries >= 1

    # Persistent failure on LG class -> rejects LG samples honestly, saves only HEALTHY.
    class _AlwaysFailLgEngine(BaseSimulationEngine):
        def __init__(self) -> None:
            self._delegate = PythonCableSimulationEngine()

        @property
        def backend_name(self) -> str:
            return "partial_fail_engine"

        def is_available(self) -> bool:
            return True

        def availability_details(self) -> dict[str, Any]:
            return {"backend_name": self.backend_name, "available": True}

        def get_capabilities(self) -> dict[str, Any]:
            return {"backend_name": self.backend_name}

        def run(self, request: SimulationRequest) -> SimulationResult:
            if request.operating_class == OperatingClass.LG:
                raise RuntimeError("Persistent LG solver failure")
            return self._delegate.run(request)

    agent_partial = DatasetGenerationAgent(
        test_settings,
        jobs_root_dir=tmp_path / "jobs_partial",
        python_engine_override=_AlwaysFailLgEngine(),
    )
    out_partial = agent_partial.run(
        "Generate 6 samples with LG and Healthy classes",
        max_retries=1,
        persist_to_db=False,
    )
    assert out_partial.status == JobStatus.COMPLETED_WITH_WARNINGS
    assert out_partial.report is not None
    assert out_partial.report.accepted_count == 3
    assert out_partial.report.rejected_count == 3
    assert len(out_partial.report.rejected_samples) == 3
    assert all(
        "Persistent LG solver failure" in "; ".join(item["failure_reasons"])
        for item in out_partial.report.rejected_samples
    )
    assert out_partial.report.saved_dataset_paths is not None
    assert out_partial.report.saved_dataset_paths["accepted_tensor_shape"] == [3, 10000, 6]

    # All samples fail -> job status MUST be FAILED (never COMPLETED) and no dataset invented.
    class _AlwaysFailEngine(BaseSimulationEngine):
        @property
        def backend_name(self) -> str:
            return "always_fail_engine"

        def is_available(self) -> bool:
            return True

        def availability_details(self) -> dict[str, Any]:
            return {"backend_name": self.backend_name, "available": True}

        def get_capabilities(self) -> dict[str, Any]:
            return {"backend_name": self.backend_name}

        def run(self, request: SimulationRequest) -> SimulationResult:
            raise RuntimeError("Total engine failure")

    agent_fail = DatasetGenerationAgent(
        test_settings,
        jobs_root_dir=tmp_path / "jobs_all_fail",
        python_engine_override=_AlwaysFailEngine(),
    )
    out_fail = agent_fail.run(
        "Generate 4 samples with LG and Healthy classes",
        max_retries=1,
        persist_to_db=False,
    )
    assert out_fail.status == JobStatus.FAILED
    assert out_fail.report is not None
    assert out_fail.report.accepted_count == 0
    assert out_fail.report.rejected_count == 4
    assert out_fail.report.saved_dataset_paths is None


@pytest.mark.unit
def test_agent_resumable_chunked_execution_and_label_validation(
    test_settings: AppSettings,
    tmp_path: Path,
) -> None:
    """Interrupting after 1 chunk persists checkpoint and resumes remaining scenarios cleanly."""
    agent = DatasetGenerationAgent(test_settings, jobs_root_dir=tmp_path / "jobs_resume")
    prompt = "Generate 12 samples across all 6 classes with varying distances and loads"

    paused = agent.run(
        prompt,
        job_id="resume-job-001",
        chunk_size=6,
        max_chunks_per_run=1,
        persist_to_db=False,
    )
    assert paused.status == JobStatus.PAUSED
    assert paused.progress.accepted_count == 6
    assert paused.progress.completion_pct == pytest.approx(50.0)

    # New agent instance loading from disk restores checkpoint and finishes remaining 6 samples.
    agent_restarted = DatasetGenerationAgent(test_settings, jobs_root_dir=tmp_path / "jobs_resume")
    resumed = agent_restarted.resume("resume-job-001")
    assert resumed.status == JobStatus.COMPLETED
    assert resumed.report is not None
    assert resumed.report.accepted_count == 12
    assert resumed.report.total_attempted == 12
    assert resumed.progress.completion_pct == pytest.approx(100.0)

    # Finalized job cannot be resumed again.
    with pytest.raises(ConflictError):
        agent_restarted.resume("resume-job-001")

    # Verify ValidationAgent rejects tampered metadata labels.
    sc = ScenarioBuilder().build(
        operating_class=OperatingClass.LG,
        fault_phases=("A",),
        fault_location_km=4.0,
        fault_resistance_ohm=5.0,
    )
    res = PythonCableSimulationEngine().run(sc.to_simulation_request())
    res.metadata.fault_location_km = 9.0
    lbl_ok, lbl_errs = ValidationAgent().validate_labels(sc, res)
    assert lbl_ok is False
    assert any("disagrees" in err for err in lbl_errs)


@pytest.mark.unit
def test_agent_supports_arbitrary_sample_counts_across_recursion_slices(
    test_settings: AppSettings,
    tmp_path: Path,
) -> None:
    """Verify dynamic recursion sizing and seamless auto-continuation across GraphRecursionError slices."""
    agent_default = DatasetGenerationAgent(test_settings, jobs_root_dir=tmp_path / "jobs_default")
    # Dynamic upfront recursion limit must scale past 78 cleanly for large requests like 1,000 or 10,000 samples.
    est_1k = agent_default._estimate_recursion_limit(
        {
            "raw_prompt": "Generate 1000 samples with all 6 classes",
            "chunk_size": 6,
        }
    )
    est_10k = agent_default._estimate_recursion_limit(
        {
            "raw_prompt": "Generate 10000 samples across all fault types",
            "chunk_size": 1,
        }
    )
    assert est_1k >= 2000
    assert est_10k >= 20000

    # Force a tiny per-invocation slice budget so 24 scenarios (chunk_size=2 -> 12 chunks) must auto-continue.
    sliced_agent = DatasetGenerationAgent(
        test_settings,
        jobs_root_dir=tmp_path / "jobs_sliced",
        recursion_slice_limit=8,
    )
    out = sliced_agent.run(
        "Generate 24 samples across LG, LL, LLG, LLL, HIGH_R, HEALTHY classes",
        job_id="sliced-job-24",
        chunk_size=2,
        persist_to_db=False,
    )
    assert out.status == JobStatus.COMPLETED
    assert out.report is not None
    assert out.report.accepted_count == 24
    assert out.progress.completion_pct == pytest.approx(100.0)

