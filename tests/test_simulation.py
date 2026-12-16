"""Tests for Phase 2 electrical cable simulation engine, adapters, validation, and physics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from sqlalchemy.orm import Session

from src.core.config import AppSettings
from src.core.exceptions import SimulationError, SimulationUnavailableError, SimulationValidationError
from src.db.repositories import SimulationRunRepository
from src.simulation import (
    CHANNEL_NAMES,
    BaseSimulationEngine,
    MatlabSimulinkSimulationEngine,
    OperatingClass,
    PythonCableSimulationEngine,
    SimulationRequest,
    SimulationService,
    SimulationValidator,
)


@pytest.mark.unit
def test_reference_cable_configuration_values(test_settings: AppSettings) -> None:
    """Reference configuration matches the base paper parameters."""
    cable = test_settings.cable
    sim = test_settings.simulation

    assert cable.length_km == pytest.approx(10.0)
    assert cable.rated_voltage_kv == pytest.approx(11.0)
    assert cable.nominal_frequency_hz == pytest.approx(50.0)
    assert sim.sampling_rate_hz == pytest.approx(50000.0)
    assert cable.resistance_ohm_per_km == pytest.approx(0.32)
    assert cable.inductance_mh_per_km == pytest.approx(0.38)
    assert cable.capacitance_uf_per_km == pytest.approx(0.21)
    assert cable.conductance_s_per_km == pytest.approx(1.0e-6)
    assert sim.fault_resistance_ohm_range == (0.1, 100.0)


@pytest.mark.unit
def test_abstract_simulation_interface_cannot_be_instantiated() -> None:
    """BaseSimulationEngine enforces abstract methods."""
    with pytest.raises(TypeError):
        BaseSimulationEngine()  # type: ignore[abstract]


@pytest.mark.unit
def test_python_engine_simulates_all_six_operating_classes_physically(
    test_settings: AppSettings,
    tmp_path: Path,
) -> None:
    """Run one validated simulation per operating class and verify physical fault signatures."""
    service = SimulationService(test_settings)
    suite = service.run_reference_suite(
        adapter="python",
        fault_location_km=4.5,
        fault_resistance_ohm=5.0,
        high_r_resistance_ohm=250.0,
        inception_angle_deg=45.0,
        save_config=True,
        output_dir=tmp_path / "sim_artifacts",
    )

    assert set(suite.keys()) == set(OperatingClass)

    healthy_res, healthy_cfg = suite[OperatingClass.HEALTHY]
    assert healthy_cfg is not None and healthy_cfg.exists()
    assert healthy_res.to_array().shape == (10000, 6)
    assert list(healthy_res.to_dataframe().columns) == ["time_s", *CHANNEL_NAMES]
    assert healthy_res.metadata.is_validated_emt is False
    assert any("not equivalent" in lim.lower() for lim in healthy_res.metadata.limitations)

    # Healthy: balanced phase RMS and negligible zero-sequence residual current.
    healthy_i0 = (healthy_res.ia + healthy_res.ib + healthy_res.ic) / 3.0
    assert float(np.sqrt(np.mean(healthy_i0**2))) < 1e-2

    # LG (Phase A): Ia post-fault RMS increases substantially while healthy phases stay near pre-fault.
    lg_res, _ = suite[OperatingClass.LG]
    lg_stats = lg_res.metadata.channel_stats
    assert lg_stats["Ia"].rms_postfault > 2.0 * lg_stats["Ia"].rms_prefault
    assert lg_stats["Ib"].rms_postfault < 1.5 * lg_stats["Ib"].rms_prefault
    lg_i0_post = (lg_res.ia[3000:] + lg_res.ib[3000:] + lg_res.ic[3000:]) / 3.0
    assert float(np.sqrt(np.mean(lg_i0_post**2))) > 50.0

    # LL (Phases A & B): Ia and Ib surge while zero-sequence residual I0 stays near zero.
    ll_res, _ = suite[OperatingClass.LL]
    ll_stats = ll_res.metadata.channel_stats
    assert ll_stats["Ia"].rms_postfault > 2.0 * ll_stats["Ia"].rms_prefault
    assert ll_stats["Ib"].rms_postfault > 2.0 * ll_stats["Ib"].rms_prefault
    assert ll_stats["Ic"].rms_postfault < 1.2 * ll_stats["Ic"].rms_prefault
    ll_i0_post = (ll_res.ia[3000:] + ll_res.ib[3000:] + ll_res.ic[3000:]) / 3.0
    assert float(np.sqrt(np.mean(ll_i0_post**2))) < 1.0

    # LLG (Phases A & B to ground): both Ia, Ib surge AND significant ground current I0 flows.
    llg_res, _ = suite[OperatingClass.LLG]
    llg_stats = llg_res.metadata.channel_stats
    assert llg_stats["Ia"].rms_postfault > 2.0 * llg_stats["Ia"].rms_prefault
    assert llg_stats["Ib"].rms_postfault > 2.0 * llg_stats["Ib"].rms_prefault
    llg_i0_post = (llg_res.ia[3000:] + llg_res.ib[3000:] + llg_res.ic[3000:]) / 3.0
    assert float(np.sqrt(np.mean(llg_i0_post**2))) > 50.0

    # LLL (3-phase symmetrical): all three currents surge symmetrically and sending voltages sag.
    lll_res, _ = suite[OperatingClass.LLL]
    lll_stats = lll_res.metadata.channel_stats
    for ph in ("Ia", "Ib", "Ic"):
        assert lll_stats[ph].rms_postfault > 2.0 * lll_stats[ph].rms_prefault
    for vh in ("Va", "Vb", "Vc"):
        assert lll_stats[vh].rms_postfault < lll_stats[vh].rms_prefault

    # HIGH_R (250 ohm): subtle fault current with clear non-zero zero-sequence residual I0.
    high_r_res, _ = suite[OperatingClass.HIGH_R]
    high_r_i0_post = (high_r_res.ia[3000:] + high_r_res.ib[3000:] + high_r_res.ic[3000:]) / 3.0
    assert float(np.sqrt(np.mean(high_r_i0_post**2))) > 2.0


@pytest.mark.unit
def test_simulation_parameter_configurability_and_determinism(
    test_settings: AppSettings,
) -> None:
    """Verify configurable fault location, resistance, load, inception angle, and repeatability."""
    engine = PythonCableSimulationEngine()

    # 1. Closer fault yields higher fault current than distant fault.
    req_near = SimulationRequest.from_app_settings(
        test_settings,
        operating_class=OperatingClass.LG,
        fault_location_km=1.5,
        fault_resistance_ohm=2.0,
        inception_angle_deg=90.0,
    )
    req_far = SimulationRequest.from_app_settings(
        test_settings,
        operating_class=OperatingClass.LG,
        fault_location_km=8.5,
        fault_resistance_ohm=2.0,
        inception_angle_deg=90.0,
    )
    res_near = engine.run(req_near)
    res_far = engine.run(req_far)
    assert res_near.metadata.channel_stats["Ia"].rms_postfault > (
        res_far.metadata.channel_stats["Ia"].rms_postfault
    )

    # 2. Lower fault resistance yields higher fault current than higher resistance.
    req_low_r = SimulationRequest.from_app_settings(
        test_settings,
        operating_class=OperatingClass.LG,
        fault_location_km=5.0,
        fault_resistance_ohm=0.5,
        inception_angle_deg=90.0,
    )
    req_high_r_std = SimulationRequest.from_app_settings(
        test_settings,
        operating_class=OperatingClass.LG,
        fault_location_km=5.0,
        fault_resistance_ohm=50.0,
        inception_angle_deg=90.0,
    )
    assert engine.run(req_low_r).metadata.channel_stats["Ia"].rms_postfault > (
        engine.run(req_high_r_std).metadata.channel_stats["Ia"].rms_postfault
    )

    # 3. Higher load MW increases pre-fault steady-state current.
    req_light_load = SimulationRequest.from_app_settings(
        test_settings, operating_class=OperatingClass.HEALTHY, load_power_mw=2.0
    )
    req_heavy_load = SimulationRequest.from_app_settings(
        test_settings, operating_class=OperatingClass.HEALTHY, load_power_mw=8.0
    )
    assert engine.run(req_heavy_load).metadata.channel_stats["Ia"].rms_prefault > (
        3.0 * engine.run(req_light_load).metadata.channel_stats["Ia"].rms_prefault
    )

    # 4. Different inception angles produce distinct inception timestamps.
    req_ang_0 = SimulationRequest.from_app_settings(
        test_settings, operating_class=OperatingClass.LG, inception_angle_deg=0.0
    )
    req_ang_90 = SimulationRequest.from_app_settings(
        test_settings, operating_class=OperatingClass.LG, inception_angle_deg=90.0
    )
    res_0 = engine.run(req_ang_0)
    res_90 = engine.run(req_ang_90)
    assert res_0.metadata.actual_inception_time_sec != res_90.metadata.actual_inception_time_sec

    # 5. Identical physical configuration produces bit-for-bit deterministic waveforms & hash.
    req_dup = SimulationRequest.from_app_settings(
        test_settings,
        operating_class=OperatingClass.LG,
        fault_location_km=1.5,
        fault_resistance_ohm=2.0,
        inception_angle_deg=90.0,
    )
    res_near_repeat = engine.run(req_dup)
    assert req_near.reproducibility_hash() == req_dup.reproducibility_hash()
    assert np.array_equal(res_near.to_array(), res_near_repeat.to_array())


@pytest.mark.unit
def test_reproducible_config_saved_and_loadable(
    test_settings: AppSettings,
    tmp_path: Path,
) -> None:
    """Saved YAML config artifact can be reloaded into an identical SimulationRequest."""
    service = SimulationService(test_settings)
    request = SimulationRequest.from_app_settings(
        test_settings,
        operating_class=OperatingClass.LLG,
        fault_phases=("B", "C"),
        fault_location_km=6.2,
        fault_resistance_ohm=12.0,
        ground_resistance_ohm=4.0,
        inception_angle_deg=120.0,
    )
    result, config_path = service.run_simulation(
        request,
        adapter="python",
        save_config=True,
        output_dir=tmp_path / "repro",
    )
    assert config_path is not None and config_path.exists()

    with config_path.open("r", encoding="utf-8") as handle:
        saved_doc = yaml.safe_load(handle)

    reloaded_request = SimulationRequest.model_validate(saved_doc["request"])
    assert saved_doc["reproducibility_hash"] == result.metadata.reproducibility_hash
    assert reloaded_request.reproducibility_hash() == request.reproducibility_hash()
    assert reloaded_request.fault_phases == ("B", "C")
    assert reloaded_request.ground_resistance_ohm == pytest.approx(4.0)


@pytest.mark.unit
def test_validator_rejects_corrupted_outputs(test_settings: AppSettings) -> None:
    """SimulationValidator detects dimension mismatches, bad sampling rates, and NaN values."""
    engine = PythonCableSimulationEngine()
    validator = SimulationValidator()
    request = SimulationRequest.from_app_settings(test_settings, operating_class=OperatingClass.HEALTHY)
    result = engine.run(request)

    # 1. Dimension mismatch
    bad_len = engine.run(request)
    bad_len.va = bad_len.va[:-10]
    with pytest.raises(SimulationValidationError, match="invalid shape"):
        validator.validate(request, bad_len)

    # 2. Sampling frequency mismatch
    bad_fs = engine.run(request)
    bad_fs.time_s = bad_fs.time_s * 1.5
    with pytest.raises(SimulationValidationError, match="sampling frequency"):
        validator.validate(request, bad_fs)

    # 3. Non-finite NaN value
    bad_nan = engine.run(request)
    bad_nan.ib[500] = np.nan
    with pytest.raises(SimulationValidationError, match="non-finite"):
        validator.validate(request, bad_nan)

    # Valid run passes cleanly
    validator.validate(request, result)


@pytest.mark.unit
def test_matlab_adapter_unavailable_and_mocked_execution(
    test_settings: AppSettings,
    tmp_path: Path,
) -> None:
    """Verify MATLAB adapter unavailability handling and mocked execution + error paths."""
    unavailable_adapter = MatlabSimulinkSimulationEngine(model_path=None)
    assert unavailable_adapter.is_available() is False
    req = SimulationRequest.from_app_settings(test_settings, operating_class=OperatingClass.LG)
    with pytest.raises(SimulationUnavailableError):
        unavailable_adapter.run(req)

    # Mocked MATLAB engine with an existing placeholder .slx file.
    slx_path = tmp_path / "cable_fault_model.slx"
    slx_path.write_text("mock simulink model", encoding="utf-8")

    class _MockWorkspace(dict):
        pass

    class _MockMatlabEngine:
        def __init__(self, should_fail: bool = False) -> None:
            self.workspace = _MockWorkspace()
            self.should_fail = should_fail
            self.quit_called = False

        def cd(self, _path: str, nargout: int = 0) -> None:
            return None

        def load_system(self, _name: str, nargout: int = 0) -> None:
            return None

        def sim(self, _name: str, nargout: int = 1) -> dict[str, Any]:
            if self.should_fail:
                raise RuntimeError("Simulink solver failure")
            n = int(round(req.duration_sec * req.sampling_rate_hz))
            t = np.arange(n, dtype=np.float64) / req.sampling_rate_hz
            v_peak = np.sqrt(2.0 / 3.0) * req.cable.rated_voltage_kv * 1e3
            omega = 2.0 * np.pi * req.cable.nominal_frequency_hz
            return {
                "time_s": t,
                "Va": v_peak * np.sin(omega * t),
                "Vb": v_peak * np.sin(omega * t - 2.0 * np.pi / 3.0),
                "Vc": v_peak * np.sin(omega * t + 2.0 * np.pi / 3.0),
                "Ia": 300.0 * np.sin(omega * t),
                "Ib": 300.0 * np.sin(omega * t - 2.0 * np.pi / 3.0),
                "Ic": 300.0 * np.sin(omega * t + 2.0 * np.pi / 3.0),
            }

        def quit(self) -> None:
            self.quit_called = True

    ok_eng = _MockMatlabEngine(should_fail=False)
    adapter = MatlabSimulinkSimulationEngine(model_path=slx_path, engine_factory=lambda: ok_eng)
    assert adapter.is_available() is True
    res = adapter.run(req)
    assert ok_eng.quit_called is True
    assert res.metadata.backend_name == "matlab_simulink"
    assert res.metadata.is_validated_emt is True
    assert ok_eng.workspace["r_ohm_per_km"] == pytest.approx(0.32)
    SimulationValidator().validate(req, res)

    fail_eng = _MockMatlabEngine(should_fail=True)
    failing_adapter = MatlabSimulinkSimulationEngine(
        model_path=slx_path, engine_factory=lambda: fail_eng
    )
    with pytest.raises(SimulationError, match="Simulink solver failure"):
        failing_adapter.run(req)
    assert fail_eng.quit_called is True


@pytest.mark.integration
def test_simulation_service_persists_db_runs_and_records_failures(
    test_settings: AppSettings,
    db_session: Session,
    seeded_cable_profile,
    tmp_path: Path,
) -> None:
    """SimulationService records COMPLETED and FAILED runs in SQLite."""
    service = SimulationService(test_settings)
    req_ok = SimulationRequest.from_app_settings(test_settings, operating_class=OperatingClass.LLL)
    result, _ = service.run_simulation(
        req_ok,
        adapter="python",
        save_config=True,
        output_dir=tmp_path / "artifacts",
        db_session=db_session,
        cable_profile_id=seeded_cable_profile.id,
    )

    sim_repo = SimulationRunRepository(db_session)
    saved_ok = sim_repo.get_by_uuid(result.metadata.simulation_id)
    assert saved_ok is not None
    assert saved_ok.status == "COMPLETED"
    assert saved_ok.sampling_rate_hz == pytest.approx(50000.0)

    # Trigger failure path using unavailable MATLAB adapter + failing Python engine test.
    class _CrashingEngine(PythonCableSimulationEngine):
        def run(self, request: SimulationRequest):
            raise RuntimeError("Injected numerical crash")

    crashing_service = SimulationService(test_settings, python_engine=_CrashingEngine())
    req_fail = SimulationRequest.from_app_settings(test_settings, operating_class=OperatingClass.LG)
    with pytest.raises(SimulationError, match="Injected numerical crash"):
        crashing_service.run_simulation(
            req_fail,
            adapter="python",
            save_config=False,
            db_session=db_session,
            cable_profile_id=seeded_cable_profile.id,
        )

    saved_fail = sim_repo.get_by_uuid(req_fail.simulation_id)
    assert saved_fail is not None
    assert saved_fail.status == "FAILED"
    assert "Injected numerical crash" in (saved_fail.error_message or "")
