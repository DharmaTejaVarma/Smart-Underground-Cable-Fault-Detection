"""Terminal-only offline synthetic dataset generator and pipeline orchestrator."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any

# Prevent BLAS/OpenMP oversubscription when running multi-process waveform simulations
for _env_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_key, "1")

import numpy as np
import pandas as pd

from data_generation.config import OfflineGenerationConfig, load_generation_config
from data_generation.preprocessing.preprocessing import run_offline_preprocessing_and_split
from data_generation.simulation_engine.base_engine import (
    CHANNEL_NAMES,
    CableParameters,
    OperatingClass,
    SourceLoadParameters,
)
from data_generation.simulation_engine.python_engine import (
    select_simulation_engine,
    verify_engine_health,
)
from data_generation.utils.logging_config import setup_generation_logging
from data_generation.utils.metadata import (
    CLASS_ORDER,
    generate_dataset_plots,
    write_dataset_metadata_bundle,
)
from data_generation.utils.reproducibility import (
    apply_calibrated_measurement_noise,
    derive_class_seed,
    derive_sample_seed,
)
from data_generation.validation.dataset_validator import validate_completed_dataset
from data_generation.validation.signal_validator import OfflineSignalValidator
from src.dataset.labeling import CLASS_TO_INDEX
from src.dataset.parameter_sampler import CableVariationConfig, ParameterSampler, ParameterSamplingConfig
from src.dataset.scenario_builder import FaultScenario, ScenarioBuilder

# Process-local cached worker engine + validator to avoid re-instantiating per simulation
_WORKER_ENGINE: Any = None
_WORKER_VALIDATOR: OfflineSignalValidator | None = None
_WORKER_CFG: OfflineGenerationConfig | None = None


def _simulate_single_worker(task: tuple[dict[str, Any], dict[str, Any], int]) -> dict[str, Any]:
    """Simulate, validate, and optionally noise-augment one scenario inside a worker process."""
    global _WORKER_ENGINE, _WORKER_VALIDATOR, _WORKER_CFG
    cfg_dict, scenario_dict, sample_seed = task

    if _WORKER_CFG is None:
        _WORKER_CFG = OfflineGenerationConfig.model_validate(cfg_dict)
        _WORKER_ENGINE = select_simulation_engine(
            _WORKER_CFG.simulation.adapter,
            matlab_model_path=_WORKER_CFG.simulation.matlab_model_path,
        )
        _WORKER_VALIDATOR = OfflineSignalValidator(_WORKER_CFG)

    cfg = _WORKER_CFG
    engine = _WORKER_ENGINE
    validator = _WORKER_VALIDATOR
    assert cfg is not None and engine is not None and validator is not None

    scenario = FaultScenario.model_validate(scenario_dict)
    rng = np.random.default_rng(sample_seed)
    max_attempts = max(1, cfg.dataset.max_retries_per_sample + 1)
    failure_reasons: list[str] = []

    for attempt in range(1, max_attempts + 1):
        try:
            req = scenario.to_simulation_request()
            if attempt > 1:
                # Perturb inception angle slightly across retries when recovery is needed
                req.inception_angle_deg = round((req.inception_angle_deg + 1.5 * attempt) % 360.0, 4)

            result = engine.run(req)
            valid, reasons, ch_stats = validator.validate_sample(scenario, req, result)
            if not valid:
                failure_reasons.extend(reasons)
                continue

            wf_arr = result.to_array().astype(np.float32)
            snr_db_used: float | None = None
            if cfg.sampling_bounds.measurement_noise_enabled:
                lo_snr, hi_snr = cfg.sampling_bounds.snr_db_range
                snr_db_used = round(float(rng.uniform(lo_snr, hi_snr)), 3)
                wf_arr = apply_calibrated_measurement_noise(wf_arr, snr_db=snr_db_used, rng=rng)
                if not np.all(np.isfinite(wf_arr)):
                    failure_reasons.append("Non-finite value produced after measurement noise augmentation.")
                    continue

            op = scenario.label.operating_class
            meta_row = {
                "sample_id": f"{op.value}_{scenario.scenario_index:05d}",
                "scenario_id": scenario.scenario_id,
                "scenario_index": scenario.scenario_index,
                "operating_class": op.value,
                "class_index": CLASS_TO_INDEX[op],
                "fault_subtype": scenario.label.fault_subtype,
                "fault_phases": "".join(scenario.label.fault_phases) if scenario.label.fault_phases else "NONE",
                "fault_location_km": scenario.label.fault_location_km,
                "fault_resistance_ohm": scenario.label.fault_resistance_ohm,
                "ground_resistance_ohm": scenario.label.ground_resistance_ohm,
                "inception_angle_deg": scenario.inception_angle_deg,
                "cable_length_km": scenario.cable_parameters.length_km,
                "rated_voltage_kv": scenario.cable_parameters.rated_voltage_kv,
                "nominal_frequency_hz": scenario.cable_parameters.nominal_frequency_hz,
                "sampling_rate_hz": scenario.simulation_settings.sampling_rate_hz,
                "resistance_ohm_per_km": scenario.cable_parameters.resistance_ohm_per_km,
                "inductance_mh_per_km": scenario.cable_parameters.inductance_mh_per_km,
                "capacitance_uf_per_km": scenario.cable_parameters.capacitance_uf_per_km,
                "source_resistance_ohm": scenario.source_load_parameters.source_resistance_ohm,
                "source_inductance_mh": scenario.source_load_parameters.source_inductance_mh,
                "load_power_mw": scenario.source_load_parameters.load_power_mw,
                "load_power_factor": scenario.source_load_parameters.load_power_factor,
                "measurement_snr_db": snr_db_used,
                "reproducibility_hash": result.metadata.reproducibility_hash,
                "backend_name": result.metadata.backend_name,
                **ch_stats,
            }
            return {
                "accepted": True,
                "scenario_index": scenario.scenario_index,
                "waveform": wf_arr,
                "time_s": result.time_s.astype(np.float32),
                "metadata": meta_row,
                "y_class": CLASS_TO_INDEX[op],
                "y_distance_km": np.float32(np.nan if scenario.label.fault_location_km is None else scenario.label.fault_location_km),
            }
        except Exception as exc:
            failure_reasons.append(str(exc))

    return {
        "accepted": False,
        "scenario_index": scenario.scenario_index,
        "rejection": {
            "sample_id": f"{scenario.label.operating_class.value}_{scenario.scenario_index:05d}",
            "scenario_id": scenario.scenario_id,
            "operating_class": scenario.label.operating_class.value,
            "reasons": " | ".join(dict.fromkeys(failure_reasons)) or "Simulation validation failure",
        },
    }


def _build_class_scenarios(
    operating_class: OperatingClass,
    *,
    num_samples: int,
    class_seed: int,
    cfg: OfflineGenerationConfig,
) -> list[FaultScenario]:
    """Sample diverse, reproducible simulation scenarios for one operating class."""
    b_cfg = cfg.sampling_bounds
    c_cfg = cfg.cable
    s_cfg = cfg.simulation

    sampling_cfg = ParameterSamplingConfig(
        base_cable=CableParameters(
            profile_name=c_cfg.profile_name,
            cable_type=c_cfg.cable_type,
            length_km=c_cfg.length_km,
            rated_voltage_kv=c_cfg.rated_voltage_kv,
            nominal_frequency_hz=c_cfg.nominal_frequency_hz,
            resistance_ohm_per_km=c_cfg.resistance_ohm_per_km,
            inductance_mh_per_km=c_cfg.inductance_mh_per_km,
            capacitance_uf_per_km=c_cfg.capacitance_uf_per_km,
            conductance_s_per_km=c_cfg.conductance_s_per_km,
            zero_sequence_factor_r=c_cfg.zero_sequence_factor_r,
            zero_sequence_factor_l=c_cfg.zero_sequence_factor_l,
            zero_sequence_factor_c=c_cfg.zero_sequence_factor_c,
        ),
        base_source_load=SourceLoadParameters(),
        cable_variation=CableVariationConfig(
            enabled=b_cfg.cable_variation_enabled,
            resistance_pct_variation=b_cfg.cable_param_variation_pct,
            inductance_pct_variation=b_cfg.cable_param_variation_pct,
            capacitance_pct_variation=b_cfg.cable_param_variation_pct,
            conductance_pct_variation=b_cfg.cable_param_variation_pct,
            zero_sequence_pct_variation=b_cfg.cable_param_variation_pct,
        ),
        fault_location_km_range=b_cfg.fault_location_km_range,
        endpoint_margin_km=b_cfg.endpoint_margin_km,
        fault_resistance_ohm_range=b_cfg.standard_resistance_ohm_range,
        high_r_resistance_ohm_range=b_cfg.high_r_resistance_ohm_range,
        ground_resistance_ohm_range=b_cfg.ground_resistance_ohm_range,
        inception_angle_deg_range=b_cfg.inception_angle_deg_range,
        load_power_mw_range=b_cfg.load_power_mw_range,
        load_power_factor_range=b_cfg.load_power_factor_range,
        sampling_rate_hz=s_cfg.sampling_rate_hz,
        duration_sec=s_cfg.duration_sec,
        pre_fault_duration_sec=s_cfg.pre_fault_duration_sec,
        num_pi_sections=s_cfg.num_pi_sections,
        measurement_end=s_cfg.measurement_end,
        high_r_nonlinear_arc=s_cfg.high_r_nonlinear_arc,
    )

    sampler = ParameterSampler(sampling_cfg, seed=class_seed)
    builder = ScenarioBuilder(sampling_cfg)
    src_rng = np.random.default_rng(class_seed + 997)
    scenarios: list[FaultScenario] = []

    for idx in range(num_samples):
        sampled = sampler.sample_for_class(operating_class)
        # Also sample source impedance variations deterministically
        sampled.source_load_parameters.source_resistance_ohm = round(
            float(src_rng.uniform(*b_cfg.source_resistance_ohm_range)), 4
        )
        sampled.source_load_parameters.source_inductance_mh = round(
            float(src_rng.uniform(*b_cfg.source_inductance_mh_range)), 4
        )
        scenarios.append(builder.build_from_sampled(sampled, scenario_index=idx, seed=class_seed))

    return scenarios


def generate_class_dataset(
    operating_class: OperatingClass,
    *,
    cfg: OfflineGenerationConfig,
    samples: int | None = None,
    seed: int | None = None,
    resume: bool = True,
    workers: int | None = None,
    datasets_root: Path | None = None,
) -> dict[str, Any]:
    """Generate, validate, and save raw `.npz` batch shards for a single operating class."""
    logger = setup_generation_logging()
    root_dir = (datasets_root or cfg.resolve_output_root()).resolve()
    cls_dir = root_dir / "raw" / operating_class.value

    if not resume and cls_dir.exists():
        shutil.rmtree(cls_dir)
    cls_dir.mkdir(parents=True, exist_ok=True)

    target_samples = samples if samples is not None else cfg.dataset.samples_per_class
    base_seed = seed if seed is not None else cfg.dataset.random_seed
    class_seed = derive_class_seed(base_seed, operating_class.value)
    worker_count = workers if workers is not None else cfg.dataset.workers
    if worker_count <= 0:
        worker_count = min(8, max(1, os.cpu_count() or 1))

    # Validate engine physics health before launching batch generation
    engine = select_simulation_engine(
        cfg.simulation.adapter,
        matlab_model_path=cfg.simulation.matlab_model_path,
    )
    verify_engine_health(engine, cfg)

    state_file = cls_dir / "generation_state.json"
    meta_csv = cls_dir / "class_metadata.csv"
    rej_csv = cls_dir / "rejected_samples.csv"

    completed_indices: set[int] = set()
    next_shard_idx = 0
    existing_meta = pd.DataFrame()
    existing_rej = pd.DataFrame()

    if resume and state_file.exists():
        state_data = json.loads(state_file.read_text(encoding="utf-8"))
        completed_indices = {int(i) for i in state_data.get("completed_indices", [])}
        next_shard_idx = int(state_data.get("next_shard_idx", len(list(cls_dir.glob("batch_*.npz")))))
        if meta_csv.exists():
            existing_meta = pd.read_csv(meta_csv)
        if rej_csv.exists():
            existing_rej = pd.read_csv(rej_csv)

    scenarios = _build_class_scenarios(
        operating_class,
        num_samples=target_samples,
        class_seed=class_seed,
        cfg=cfg,
    )
    pending_scenarios = [sc for sc in scenarios if sc.scenario_index not in completed_indices]

    logger.info(
        "%s generation starting: target=%d, already_completed=%d, pending=%d, workers=%d, seed=%d",
        operating_class.value,
        target_samples,
        len(completed_indices),
        len(pending_scenarios),
        worker_count,
        class_seed,
    )

    if not pending_scenarios:
        return {
            "operating_class": operating_class.value,
            "target_samples": target_samples,
            "accepted_count": int(len(existing_meta)),
            "rejected_count": int(len(existing_rej)),
            "resumed_skipped": len(completed_indices),
            "shards": len(list(cls_dir.glob("batch_*.npz"))),
        }

    cfg_dump = cfg.model_dump(mode="json")
    shard_size = max(1, cfg.dataset.batch_shard_size)
    t_start = time.perf_counter()

    meta_rows_all = existing_meta.to_dict(orient="records") if not existing_meta.empty else []
    rej_rows_all = existing_rej.to_dict(orient="records") if not existing_rej.empty else []

    use_pool = worker_count > 1 and len(pending_scenarios) >= 8
    pool_ctx = ProcessPoolExecutor(max_workers=worker_count) if use_pool else nullcontext(None)
    with pool_ctx as pool:
        for offset in range(0, len(pending_scenarios), shard_size):
            batch_scenarios = pending_scenarios[offset : offset + shard_size]
            tasks = [
                (cfg_dump, sc.model_dump(mode="json"), derive_sample_seed(class_seed, sc.scenario_index))
                for sc in batch_scenarios
            ]

            if pool is not None:
                outcomes = list(pool.map(_simulate_single_worker, tasks, chunksize=4))
            else:
                outcomes = [_simulate_single_worker(t) for t in tasks]

            shard_wf: list[np.ndarray] = []
            shard_sids: list[str] = []
            shard_scids: list[str] = []
            shard_yc: list[int] = []
            shard_yd: list[np.float32] = []
            ref_time_s: np.ndarray | None = None

            for item in outcomes:
                completed_indices.add(int(item["scenario_index"]))
                if item["accepted"]:
                    wf = item["waveform"]
                    if ref_time_s is None:
                        ref_time_s = item["time_s"]
                    shard_wf.append(wf)
                    meta_row = item["metadata"]
                    meta_rows_all.append(meta_row)
                    shard_sids.append(str(meta_row["sample_id"]))
                    shard_scids.append(str(meta_row["scenario_id"]))
                    shard_yc.append(int(item["y_class"]))
                    shard_yd.append(item["y_distance_km"])
                else:
                    rej_rows_all.append(item["rejection"])

            if shard_wf:
                shard_path = cls_dir / f"batch_{next_shard_idx:04d}.npz"
                np.savez_compressed(
                    shard_path,
                    X=np.stack(shard_wf, axis=0).astype(np.float32),
                    time_s=ref_time_s if ref_time_s is not None else np.array([], dtype=np.float32),
                    sample_ids=np.asarray(shard_sids, dtype="<U64"),
                    scenario_ids=np.asarray(shard_scids, dtype="<U64"),
                    y_class=np.asarray(shard_yc, dtype=np.int64),
                    y_distance_km=np.asarray(shard_yd, dtype=np.float32),
                    channel_names=np.asarray(list(CHANNEL_NAMES)),
                )
                next_shard_idx += 1

            pd.DataFrame(meta_rows_all).to_csv(meta_csv, index=False)
            rej_df = (
                pd.DataFrame(rej_rows_all)
                if rej_rows_all
                else pd.DataFrame(columns=["sample_id", "scenario_id", "operating_class", "reasons"])
            )
            rej_df.to_csv(rej_csv, index=False)

            with state_file.open("w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "operating_class": operating_class.value,
                        "target_samples": target_samples,
                        "class_seed": class_seed,
                        "completed_indices": sorted(completed_indices),
                        "accepted_count": len(meta_rows_all),
                        "rejected_count": len(rej_rows_all),
                        "next_shard_idx": next_shard_idx,
                    },
                    handle,
                    indent=2,
                )

            logger.info(
                "%s progress: %d/%d completed (accepted=%d, rejected=%d)",
                operating_class.value,
                len(completed_indices),
                target_samples,
                len(meta_rows_all),
                len(rej_rows_all),
            )

    elapsed = time.perf_counter() - t_start
    logger.info(
        "%s finished in %.1fs (accepted=%d, rejected=%d)",
        operating_class.value,
        elapsed,
        len(meta_rows_all),
        len(rej_rows_all),
    )
    return {
        "operating_class": operating_class.value,
        "target_samples": target_samples,
        "accepted_count": len(meta_rows_all),
        "rejected_count": len(rej_rows_all),
        "shards": next_shard_idx,
        "elapsed_sec": round(elapsed, 2),
    }


def run_post_generation_pipeline(
    cfg: OfflineGenerationConfig,
    *,
    datasets_root: Path | None = None,
) -> dict[str, Any]:
    """Combine classes, run grouped splitting + preprocessing, validate, and build plots/manifests."""
    logger = setup_generation_logging()
    root_dir = (datasets_root or cfg.resolve_output_root()).resolve()

    logger.info("Running offline preprocessing, filtering, segmentation, and train/validation/test splitting...")
    prep_result = run_offline_preprocessing_and_split(cfg, datasets_root=root_dir)

    logger.info("Running complete dataset & split leakage validation...")
    val_report = validate_completed_dataset(cfg, datasets_root=root_dir)

    logger.info("Writing dataset metadata CSV, class_distribution.csv, and dataset_manifest.json...")
    meta_paths = write_dataset_metadata_bundle(
        cfg,
        datasets_root=root_dir,
        split_sizes=prep_result["split_sizes"],
        split_manifest_df=prep_result.get("split_manifest_df"),
        validation_summary={
            "validation_passed": val_report["validation_passed"],
            "accepted_samples": val_report["accepted_samples"],
            "rejected_samples": val_report["rejected_samples"],
            "split_leakage_count": val_report["split_leakage_count"],
        },
    )

    logger.info("Generating waveform examples, class distribution, and signal quality plots...")
    plot_paths = generate_dataset_plots(datasets_root=root_dir, validation_report=val_report)

    return {
        "preprocessing": {k: v for k, v in prep_result.items() if k != "split_manifest_df"},
        "validation_report": val_report,
        "metadata_paths": meta_paths,
        "plot_paths": plot_paths,
    }


def run_single_class_cli(operating_class: OperatingClass, argv: Sequence[str] | None = None) -> int:
    """Shared terminal CLI entry point for individual fault-class scripts."""
    parser = argparse.ArgumentParser(
        description=f"Generate offline synthetic dataset for operating class {operating_class.value}.",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML generation config file.")
    parser.add_argument("--samples", type=int, default=None, help="Number of samples to generate for this class.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override.")
    parser.add_argument("--workers", type=int, default=None, help="Worker processes (0 = auto CPU count).")
    parser.add_argument("--no-resume", action="store_true", help="Clear existing raw files for this class and regenerate.")
    parser.add_argument("--run-pipeline", action="store_true", help="Also run combined preprocessing, validation, and plots.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    cfg = load_generation_config(args.config)
    summary = generate_class_dataset(
        operating_class,
        cfg=cfg,
        samples=args.samples,
        seed=args.seed,
        resume=not args.no_resume,
        workers=args.workers,
    )
    print(json.dumps(summary, indent=2))
    if args.run_pipeline:
        pipe = run_post_generation_pipeline(cfg)
        print(json.dumps({"validation_passed": pipe["validation_report"]["validation_passed"], "split_sizes": pipe["preprocessing"]["split_sizes"]}, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Main terminal CLI entry point for generating all or individual fault classes."""
    parser = argparse.ArgumentParser(
        prog="python -m data_generation.generate_dataset",
        description="Offline synthetic underground cable fault dataset generator.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true", help="Generate all six fault/operating classes.")
    mode.add_argument("--class", dest="target_class", choices=CLASS_ORDER, help="Generate a single operating class.")
    mode.add_argument("--pipeline-only", action="store_true", help="Run validation, preprocessing, splits, and plots on existing raw data.")

    parser.add_argument("--samples-per-class", type=int, default=None, help="Samples per operating class (default from generation_config.yaml).")
    parser.add_argument("--seed", type=int, default=None, help="Reproducible base random seed.")
    parser.add_argument("--workers", type=int, default=None, help="Worker process count (0 = auto CPU cores, 1 = sequential).")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML generation config file.")
    parser.add_argument("--no-resume", action="store_true", help="Regenerate cleanly instead of resuming interrupted batches.")
    parser.add_argument("--skip-pipeline", action="store_true", help="Generate raw samples without running preprocessing/split pipeline.")

    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = load_generation_config(args.config)

    if not args.pipeline_only:
        target_classes = (
            [OperatingClass(c) for c in CLASS_ORDER]
            if args.all
            else [OperatingClass(args.target_class)]
        )
        for op_cls in target_classes:
            generate_class_dataset(
                op_cls,
                cfg=cfg,
                samples=args.samples_per_class,
                seed=args.seed,
                resume=not args.no_resume,
                workers=args.workers,
            )

    if not args.skip_pipeline:
        result = run_post_generation_pipeline(cfg)
        val_rep = result["validation_report"]
        print(
            json.dumps(
                {
                    "validation_passed": val_rep["validation_passed"],
                    "accepted_samples": val_rep["accepted_samples"],
                    "rejected_samples": val_rep["rejected_samples"],
                    "sample_counts_by_class": val_rep["sample_counts_by_class"],
                    "processed_split_sizes": val_rep["processed_split_sizes"],
                },
                indent=2,
            )
        )
        return 0 if val_rep["validation_passed"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
