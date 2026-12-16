"""Tests for Phase 3 synthetic fault scenario generator, labeling, sampling, and engine integration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.core.config import AppSettings
from src.core.exceptions import DomainValidationError
from src.dataset import (
    OPERATING_CLASS_ORDER,
    BatchScenarioConfig,
    CableVariationConfig,
    ParameterSamplingConfig,
    ScenarioBatchGenerator,
    ScenarioBuilder,
    allocate_class_counts,
    assign_scenario_label,
)
from src.simulation import OperatingClass, SimulationService


@pytest.mark.unit
def test_generate_120_balanced_scenarios_with_variations_and_null_healthy_labels(
    test_settings: AppSettings,
    tmp_path: Path,
) -> None:
    """Generate 120 balanced scenarios across all 6 classes and verify uniqueness and ranges."""
    cfg = BatchScenarioConfig.from_app_settings(
        test_settings,
        batch_name="balanced_120",
        total_samples=120,
        random_seed=42,
        class_distribution_mode="balanced",
        enable_cable_variation=True,
        cable_variation_pct=0.08,
        fault_location_km_range=(0.0, 10.0),
    )
    generator = ScenarioBatchGenerator(test_settings)
    batch = generator.generate(cfg)

    assert len(batch.scenarios) == 120
    assert batch.summary.total_scenarios == 120
    assert batch.summary.unique_scenario_ids == 120
    assert batch.summary.unique_parameter_hashes == 120
    assert batch.summary.all_ids_unique is True
    assert batch.summary.healthy_null_labels_verified is True

    # Class distribution: 20 per class across all 6 operating classes.
    assert batch.summary.class_distribution == {op.value: 20 for op in OPERATING_CLASS_ORDER}

    # Check every individual scenario invariant.
    for sc in batch.scenarios:
        if sc.label.operating_class == OperatingClass.HEALTHY:
            assert sc.label.is_faulted is False
            assert sc.label.fault_phases == ()
            assert sc.label.fault_location_km is None
            assert sc.label.normalized_fault_location is None
            assert sc.label.fault_resistance_ohm is None
            assert sc.label.ground_resistance_ohm is None
        else:
            assert sc.label.is_faulted is True
            assert len(sc.label.fault_phases) >= 1
            assert sc.label.fault_location_km is not None
            assert 0.0 < sc.label.fault_location_km < sc.cable_parameters.length_km
            assert sc.label.fault_resistance_ohm is not None
            if sc.label.operating_class == OperatingClass.HIGH_R:
                assert 100.0 <= sc.label.fault_resistance_ohm <= 1000.0
            else:
                assert 0.1 <= sc.label.fault_resistance_ohm <= 100.0
        assert 0.0 <= sc.inception_angle_deg < 360.0
        assert 1.0 <= sc.source_load_parameters.load_power_mw <= 10.0
        assert 0.80 <= sc.source_load_parameters.load_power_factor <= 0.98
        # Verify cable resistance varied within +-8% of 0.32 ohm/km.
        assert 0.32 * 0.92 - 1e-5 <= sc.cable_parameters.resistance_ohm_per_km <= 0.32 * 1.08 + 1e-5

    # Save structured artifacts and reload.
    artifacts = generator.save_batch(batch, output_dir=tmp_path / "scenarios_out")
    json_path = Path(artifacts.scenarios_json_path)
    csv_path = Path(artifacts.manifest_csv_path)
    summary_path = Path(artifacts.summary_json_path)
    assert json_path.exists()
    assert csv_path.exists()
    assert summary_path.exists()
    if artifacts.manifest_parquet_path is not None:
        assert Path(artifacts.manifest_parquet_path).exists()

    # Confirm null JSON fields for HEALTHY scenarios in saved file.
    raw_saved = json.loads(json_path.read_text(encoding="utf-8"))
    healthy_saved = [
        item for item in raw_saved["scenarios"] if item["label"]["operating_class"] == "HEALTHY"
    ]
    assert len(healthy_saved) == 20
    assert healthy_saved[0]["label"]["fault_location_km"] is None
    assert healthy_saved[0]["label"]["fault_resistance_ohm"] is None

    reloaded_summary, reloaded_scenarios = generator.load_scenarios_json(json_path)
    assert reloaded_summary.total_scenarios == 120
    assert len(reloaded_scenarios) == 120
    assert reloaded_scenarios[0].reproducibility_hash == batch.scenarios[0].reproducibility_hash


@pytest.mark.unit
def test_scenario_generation_reproducibility_with_random_seed(
    test_settings: AppSettings,
) -> None:
    """Identical random seeds yield identical scenario batches; different seeds yield distinct batches."""
    generator = ScenarioBatchGenerator(test_settings)
    cfg_a = BatchScenarioConfig.from_app_settings(
        test_settings, total_samples=102, random_seed=777, enable_cable_variation=True
    )
    cfg_b = BatchScenarioConfig.from_app_settings(
        test_settings, total_samples=102, random_seed=777, enable_cable_variation=True
    )
    cfg_c = BatchScenarioConfig.from_app_settings(
        test_settings, total_samples=102, random_seed=999, enable_cable_variation=True
    )

    batch_a = generator.generate(cfg_a)
    batch_b = generator.generate(cfg_b)
    batch_c = generator.generate(cfg_c)

    assert batch_a.batch_id == batch_b.batch_id
    assert [s.reproducibility_hash for s in batch_a.scenarios] == [
        s.reproducibility_hash for s in batch_b.scenarios
    ]
    assert batch_a.batch_id != batch_c.batch_id


@pytest.mark.unit
def test_user_defined_class_weights_and_counts_distributions(
    test_settings: AppSettings,
) -> None:
    """Verify both weighted and explicit-count class distribution modes."""
    generator = ScenarioBatchGenerator(test_settings)

    weights_cfg = BatchScenarioConfig.from_app_settings(
        test_settings,
        batch_name="weighted_100",
        total_samples=100,
        random_seed=11,
        class_distribution_mode="weights",
        class_weights={
            OperatingClass.HEALTHY: 0.40,
            OperatingClass.LG: 0.25,
            OperatingClass.LL: 0.15,
            OperatingClass.LLG: 0.10,
            OperatingClass.LLL: 0.05,
            OperatingClass.HIGH_R: 0.05,
        },
    )
    weighted_batch = generator.generate(weights_cfg)
    assert weighted_batch.summary.class_distribution == {
        "HEALTHY": 40,
        "LG": 25,
        "LL": 15,
        "LLG": 10,
        "LLL": 5,
        "HIGH_R": 5,
    }

    counts_cfg = BatchScenarioConfig.from_app_settings(
        test_settings,
        batch_name="custom_counts_105",
        total_samples=105,
        random_seed=22,
        class_distribution_mode="counts",
        class_counts={
            OperatingClass.HEALTHY: 30,
            OperatingClass.LG: 20,
            OperatingClass.LL: 15,
            OperatingClass.LLG: 15,
            OperatingClass.LLL: 10,
            OperatingClass.HIGH_R: 15,
        },
    )
    counts_batch = generator.generate(counts_cfg)
    assert counts_batch.summary.class_distribution == {
        "HEALTHY": 30,
        "LG": 20,
        "LL": 15,
        "LLG": 15,
        "LLL": 10,
        "HIGH_R": 15,
    }


@pytest.mark.unit
def test_invalid_parameter_combinations_are_prevented(test_settings: AppSettings) -> None:
    """Labeling, sampler config, and scenario builder reject invalid parameter combinations."""
    # 1. Healthy sample with non-null fault distance or resistance
    with pytest.raises(DomainValidationError, match="null fault_location_km"):
        assign_scenario_label(
            operating_class=OperatingClass.HEALTHY,
            cable_length_km=10.0,
            fault_location_km=2.0,
            fault_resistance_ohm=None,
        )

    with pytest.raises(DomainValidationError, match="null fault_location_km"):
        assign_scenario_label(
            operating_class=OperatingClass.HEALTHY,
            cable_length_km=10.0,
            fault_location_km=None,
            fault_resistance_ohm=5.0,
        )

    # 2. Fault distance outside (0, length_km)
    with pytest.raises(DomainValidationError, match="0 < d < 10.0"):
        assign_scenario_label(
            operating_class=OperatingClass.LG,
            cable_length_km=10.0,
            fault_phases=("A",),
            fault_location_km=10.5,
            fault_resistance_ohm=5.0,
        )

    # 3. Wrong phase count for operating class (LL with only 1 phase)
    builder = ScenarioBuilder(ParameterSamplingConfig.from_app_settings(test_settings))
    with pytest.raises(DomainValidationError, match="Invalid scenario label"):
        builder.build(
            operating_class=OperatingClass.LL,
            fault_phases=("A",),
            fault_location_km=4.0,
            fault_resistance_ohm=5.0,
        )

    # 4. Resistance outside configured bounds
    with pytest.raises(DomainValidationError, match="outside configured limits"):
        builder.build(
            operating_class=OperatingClass.LG,
            fault_phases=("A",),
            fault_location_km=4.0,
            fault_resistance_ohm=500.0,
        )

    # 5. Invalid sampler bounds
    with pytest.raises(ValidationError):
        ParameterSamplingConfig(
            fault_location_km_range=(2.0, 15.0),
        )
    with pytest.raises(ValidationError):
        CableVariationConfig(enabled=True, length_km_range=(12.0, 8.0))

    # 6. Mismatched allocation sum
    with pytest.raises(DomainValidationError, match="must equal total_samples"):
        allocate_class_counts(
            total_samples=50,
            mode="counts",
            class_counts={OperatingClass.HEALTHY: 10, OperatingClass.LG: 10},
        )


@pytest.mark.integration
def test_generated_scenarios_connect_to_phase2_simulation_engine(
    test_settings: AppSettings,
) -> None:
    """Execute one generated scenario per operating class through the Phase 2 simulation engine."""
    generator = ScenarioBatchGenerator(test_settings)
    cfg = BatchScenarioConfig.from_app_settings(
        test_settings,
        batch_name="engine_bridge_120",
        total_samples=120,
        random_seed=42,
        enable_cable_variation=True,
        cable_variation_pct=0.05,
    )
    batch = generator.generate(cfg)

    # Pick first scenario index for each of the 6 operating classes.
    selected_indices: list[int] = []
    for op_class in OPERATING_CLASS_ORDER:
        idx = next(
            i for i, sc in enumerate(batch.scenarios) if sc.label.operating_class == op_class
        )
        selected_indices.append(idx)

    sim_service = SimulationService(test_settings)
    completed, report = generator.execute_simulations(
        batch,
        simulation_service=sim_service,
        adapter="python",
        indices=selected_indices,
        save_sim_configs=False,
    )

    assert report.total_executed == 6
    assert report.succeeded == 6
    assert report.failed == 0
    assert report.backend_names == ["python_pi_cascade"]

    for scenario, sim_result in completed:
        assert sim_result.to_array().shape == (10000, 6)
        assert sim_result.metadata.operating_class == scenario.label.operating_class
        assert sim_result.metadata.fault_location_km == scenario.label.fault_location_km
        assert sim_result.metadata.fault_resistance_ohm == scenario.label.fault_resistance_ohm
