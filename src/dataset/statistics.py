"""Dataset class distribution and six-channel signal statistics generator."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.dataset.dataset_schema import LoadedWaveformDataset
from src.dataset.labeling import OPERATING_CLASS_ORDER
from src.simulation.base import OperatingClass

if TYPE_CHECKING:
    from src.dataset.balancer import BalancingReport
    from src.dataset.loader import ManagedDatasetBundle


class ChannelSignalStats(BaseModel):
    """Descriptive statistics for a single electrical waveform channel."""

    mean: float
    std: float
    min_value: float
    max_value: float
    rms: float
    peak_abs: float
    crest_factor: float


class DistanceSummary(BaseModel):
    """Summary of fault distance labels across faulted samples."""

    count: int
    min_km: float | None = None
    max_km: float | None = None
    mean_km: float | None = None
    std_km: float | None = None


class ClassDistributionSummary(BaseModel):
    """Counts and percentages per operating class plus faulted distance stats."""

    total_samples: int
    counts: dict[str, int]
    percentages: dict[str, float]
    healthy_count: int
    faulted_count: int
    fault_distance_summary: DistanceSummary


class DatasetStatisticsReport(BaseModel):
    """Complete statistical profile of a validated waveform dataset."""

    dataset_name: str
    num_samples: int
    sequence_length: int
    num_channels: int
    sampling_rate_hz: float
    class_distribution: ClassDistributionSummary
    overall_channel_stats: dict[str, ChannelSignalStats]
    per_class_channel_stats: dict[str, dict[str, ChannelSignalStats]]
    raw_vs_processed_comparison: dict[str, Any] | None = None


def _compute_channel_stats_for_tensor(
    tensor: np.ndarray,
    channel_names: tuple[str, ...],
) -> dict[str, ChannelSignalStats]:
    stats: dict[str, ChannelSignalStats] = {}
    for ch_idx, ch_name in enumerate(channel_names):
        vals = tensor[:, :, ch_idx]
        mean_val = float(np.mean(vals))
        std_val = float(np.std(vals))
        min_val = float(np.min(vals))
        max_val = float(np.max(vals))
        rms_val = float(np.sqrt(np.mean(np.square(vals))))
        peak_val = float(np.max(np.abs(vals)))
        crest = peak_val / rms_val if rms_val > 1e-12 else 0.0
        stats[ch_name] = ChannelSignalStats(
            mean=round(mean_val, 6),
            std=round(std_val, 6),
            min_value=round(min_val, 6),
            max_value=round(max_val, 6),
            rms=round(rms_val, 6),
            peak_abs=round(peak_val, 6),
            crest_factor=round(crest, 6),
        )
    return stats


def _compare_raw_and_processed(
    raw_waveforms: np.ndarray,
    processed_waveforms: np.ndarray,
    channel_names: tuple[str, ...],
) -> dict[str, Any]:
    """Compare raw and processed signals (when shapes match or same sample count)."""
    comparison: dict[str, Any] = {
        "raw_shape": list(raw_waveforms.shape),
        "processed_shape": list(processed_waveforms.shape),
        "per_channel": {},
    }
    same_shape = raw_waveforms.shape == processed_waveforms.shape
    for ch_idx, ch_name in enumerate(channel_names):
        raw_ch = raw_waveforms[:, :, ch_idx]
        proc_ch = processed_waveforms[:, :, ch_idx]
        raw_rms = float(np.sqrt(np.mean(np.square(raw_ch))))
        proc_rms = float(np.sqrt(np.mean(np.square(proc_ch))))
        entry: dict[str, Any] = {
            "raw_rms": round(raw_rms, 6),
            "processed_rms": round(proc_rms, 6),
            "processed_mean": round(float(np.mean(proc_ch)), 6),
            "processed_std": round(float(np.std(proc_ch)), 6),
        }
        if same_shape:
            diff = raw_ch - proc_ch
            rmse = float(np.sqrt(np.mean(np.square(diff))))
            noise_power = float(np.mean(np.square(diff)))
            sig_power = float(np.mean(np.square(raw_ch)))
            snr_db = (
                float(10.0 * np.log10(sig_power / noise_power))
                if noise_power > 1e-15 and sig_power > 0.0
                else None
            )
            entry["rmse_vs_raw"] = round(rmse, 6)
            entry["snr_db_vs_raw"] = round(snr_db, 4) if snr_db is not None else None
        comparison["per_channel"][ch_name] = entry
    return comparison


def compute_dataset_statistics(
    dataset: LoadedWaveformDataset,
    *,
    processed_waveforms: np.ndarray | None = None,
    raw_reference_waveforms: np.ndarray | None = None,
    output_path: Path | None = None,
) -> DatasetStatisticsReport:
    """Compute class distribution, per-channel signal stats, and optional raw-vs-processed metrics."""
    n = len(dataset.sample_ids)
    counts: dict[str, int] = {}
    for op in dataset.operating_classes:
        counts[op] = counts.get(op, 0) + 1
    counts = dict(sorted(counts.items()))
    percentages = {
        k: round((v / n) * 100.0, 4) if n > 0 else 0.0 for k, v in counts.items()
    }

    healthy_count = counts.get("HEALTHY", 0)
    faulted_count = n - healthy_count
    valid_dists = dataset.y_distance_km[~np.isnan(dataset.y_distance_km)]
    if len(valid_dists) > 0:
        dist_summary = DistanceSummary(
            count=int(len(valid_dists)),
            min_km=round(float(np.min(valid_dists)), 6),
            max_km=round(float(np.max(valid_dists)), 6),
            mean_km=round(float(np.mean(valid_dists)), 6),
            std_km=round(float(np.std(valid_dists)), 6),
        )
    else:
        dist_summary = DistanceSummary(count=0)

    class_dist = ClassDistributionSummary(
        total_samples=n,
        counts=counts,
        percentages=percentages,
        healthy_count=healthy_count,
        faulted_count=faulted_count,
        fault_distance_summary=dist_summary,
    )

    x_for_stats = processed_waveforms if processed_waveforms is not None else dataset.X_raw
    seq_len = int(x_for_stats.shape[1]) if x_for_stats.ndim == 3 and len(x_for_stats) > 0 else 0
    num_ch = int(x_for_stats.shape[2]) if x_for_stats.ndim == 3 and len(x_for_stats) > 0 else 6

    overall_stats = (
        _compute_channel_stats_for_tensor(x_for_stats, dataset.channel_names)
        if len(x_for_stats) > 0
        else {}
    )

    per_class_stats: dict[str, dict[str, ChannelSignalStats]] = {}
    if len(x_for_stats) > 0:
        op_arr = np.asarray(dataset.operating_classes)
        for op_name in sorted(counts.keys()):
            mask = op_arr == op_name
            per_class_stats[op_name] = _compute_channel_stats_for_tensor(
                x_for_stats[mask], dataset.channel_names
            )

    raw_ref = raw_reference_waveforms if raw_reference_waveforms is not None else dataset.X_raw
    comparison = (
        _compare_raw_and_processed(raw_ref, processed_waveforms, dataset.channel_names)
        if (processed_waveforms is not None and len(processed_waveforms) > 0)
        else None
    )

    report = DatasetStatisticsReport(
        dataset_name=dataset.dataset_name,
        num_samples=n,
        sequence_length=seq_len,
        num_channels=num_ch,
        sampling_rate_hz=dataset.sampling_rate_hz,
        class_distribution=class_dist,
        overall_channel_stats=overall_stats,
        per_class_channel_stats=per_class_stats,
        raw_vs_processed_comparison=comparison,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(report.model_dump(mode="json"), handle, indent=2)

    return report


class NumericRangeCoverage(BaseModel):
    """Coverage statistics (count, min, max, mean, std) for a scenario/cable parameter."""

    count: int
    min_value: float
    max_value: float
    mean_value: float
    std_value: float


class SplitClassBreakdown(BaseModel):
    """Class distribution and share summary for one split (train/val/test)."""

    num_samples: int
    percentage_of_total: float
    class_counts: dict[str, int]
    class_percentages: dict[str, float]


class ParameterCoverageSummary(BaseModel):
    """Parameter coverage across faulted and healthy samples."""

    numeric_parameters: dict[str, NumericRangeCoverage]
    healthy_count: int
    healthy_null_distance_verified: bool
    healthy_null_resistance_verified: bool


class ComprehensiveDatasetReport(BaseModel):
    """Phase 6 dataset management report showing distribution, parameter coverage, and split sizes."""

    dataset_name: str
    dataset_version: str
    total_samples: int
    split_sizes: dict[str, int]
    all_six_classes_distribution: dict[str, int]
    all_six_classes_percentages: dict[str, float]
    split_breakdown: dict[str, SplitClassBreakdown]
    parameter_coverage: ParameterCoverageSummary
    per_split_parameter_coverage: dict[str, ParameterCoverageSummary]
    leakage_check_passed: bool
    balancing_reports: dict[str, dict[str, Any]] = Field(default_factory=dict)
    generation_config: dict[str, Any] = Field(default_factory=dict)
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


def _summarize_parameter_coverage(bundle: ManagedDatasetBundle) -> ParameterCoverageSummary:
    df = bundle.manifest_df
    numeric_coverage: dict[str, NumericRangeCoverage] = {}
    is_healthy_arr = np.asarray(
        [op == OperatingClass.HEALTHY.value for op in bundle.operating_classes], dtype=bool
    )

    candidate_cols = (
        "fault_location_km",
        "fault_resistance_ohm",
        "ground_resistance_ohm",
        "inception_angle_deg",
        "load_power_mw",
        "load_power_factor",
        "resistance_ohm_per_km",
        "inductance_mh_per_km",
        "capacitance_uf_per_km",
    )
    for col in candidate_cols:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        if col in ("fault_location_km", "fault_resistance_ohm", "ground_resistance_ohm"):
            series = series[~is_healthy_arr]
        vals = series.dropna().to_numpy(dtype=np.float64)
        if len(vals) == 0:
            continue
        numeric_coverage[col] = NumericRangeCoverage(
            count=int(len(vals)),
            min_value=round(float(np.min(vals)), 6),
            max_value=round(float(np.max(vals)), 6),
            mean_value=round(float(np.mean(vals)), 6),
            std_value=round(float(np.std(vals)), 6),
        )

    healthy_count = int(np.sum(is_healthy_arr))
    null_dist_ok = bool(np.all(np.isnan(bundle.y_distance_km[is_healthy_arr]))) if healthy_count > 0 else True
    null_res_ok = True
    if healthy_count > 0 and "fault_resistance_ohm" in df.columns:
        healthy_res = df.loc[is_healthy_arr, "fault_resistance_ohm"]
        null_res_ok = bool(healthy_res.isna().all())

    return ParameterCoverageSummary(
        numeric_parameters=numeric_coverage,
        healthy_count=healthy_count,
        healthy_null_distance_verified=null_dist_ok,
        healthy_null_resistance_verified=null_res_ok,
    )


def generate_dataset_report(
    splits: dict[str, ManagedDatasetBundle],
    *,
    dataset_name: str,
    dataset_version: str = "v1.0.0",
    leakage_check_passed: bool = True,
    balancing_reports: dict[str, BalancingReport] | None = None,
    generation_config: dict[str, Any] | None = None,
    output_path: Path | None = None,
) -> ComprehensiveDatasetReport:
    """Generate and optionally save a comprehensive Phase 6 dataset management report."""
    split_sizes = {name: len(bundle.sample_ids) for name, bundle in splits.items()}
    total_samples = sum(split_sizes.values())

    overall_counts: dict[str, int] = {op.value: 0 for op in OPERATING_CLASS_ORDER}
    split_breakdown: dict[str, SplitClassBreakdown] = {}
    per_split_coverage: dict[str, ParameterCoverageSummary] = {}

    combined_manifests: list[pd.DataFrame] = []
    combined_ops: list[str] = []
    combined_dists: list[np.ndarray] = []

    for split_name, bundle in splits.items():
        dist = bundle.class_distribution()
        n_sp = len(bundle.sample_ids)
        for op_name, cnt in dist.items():
            overall_counts[op_name] = overall_counts.get(op_name, 0) + cnt
        split_breakdown[split_name] = SplitClassBreakdown(
            num_samples=n_sp,
            percentage_of_total=round((n_sp / total_samples) * 100.0, 2) if total_samples > 0 else 0.0,
            class_counts=dist,
            class_percentages={
                op: round((cnt / n_sp) * 100.0, 2) if n_sp > 0 else 0.0
                for op, cnt in dist.items()
            },
        )
        per_split_coverage[split_name] = _summarize_parameter_coverage(bundle)
        combined_manifests.append(bundle.manifest_df)
        combined_ops.extend(bundle.operating_classes)
        combined_dists.append(bundle.y_distance_km)

    overall_pcts = {
        op: round((cnt / total_samples) * 100.0, 2) if total_samples > 0 else 0.0
        for op, cnt in overall_counts.items()
    }

    # Build temporary combined summary frame for overall parameter coverage.
    from src.dataset.loader import ManagedDatasetBundle

    first_bundle = next(iter(splits.values()))
    merged_bundle = ManagedDatasetBundle(
        dataset_name=dataset_name,
        sample_ids=[sid for b in splits.values() for sid in b.sample_ids],
        y_class=np.concatenate([b.y_class for b in splits.values()], axis=0),
        y_distance_km=np.concatenate(combined_dists, axis=0),
        operating_classes=combined_ops,
        sampling_rate_hz=first_bundle.sampling_rate_hz,
        channel_names=first_bundle.channel_names,
        manifest_df=pd.concat(combined_manifests, ignore_index=True),
        X_raw=np.empty((total_samples, 0, 6), dtype=np.float32),
    )
    overall_coverage = _summarize_parameter_coverage(merged_bundle)

    bal_dict = (
        {k: v.model_dump(mode="json") for k, v in balancing_reports.items()}
        if balancing_reports
        else {}
    )

    report = ComprehensiveDatasetReport(
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        total_samples=total_samples,
        split_sizes=split_sizes,
        all_six_classes_distribution=overall_counts,
        all_six_classes_percentages=overall_pcts,
        split_breakdown=split_breakdown,
        parameter_coverage=overall_coverage,
        per_split_parameter_coverage=per_split_coverage,
        leakage_check_passed=leakage_check_passed,
        balancing_reports=bal_dict,
        generation_config=generation_config or {},
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(report.model_dump(mode="json"), handle, indent=2)

    return report
