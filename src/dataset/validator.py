"""Dataset validation checking dimensions, sampling rates, NaN/Inf, corrupted signals, and labels."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from src.dataset.dataset_schema import (
    DatasetValidationReport,
    LoadedWaveformDataset,
    SampleValidationRecord,
)
from src.dataset.labeling import INDEX_TO_CLASS
from src.simulation.base import CHANNEL_NAMES, OperatingClass


class DatasetValidationConfig(BaseModel):
    """Configurable thresholds for validating six-channel waveform datasets."""

    expected_num_channels: int = Field(default=6, ge=1)
    expected_channel_names: tuple[str, ...] = CHANNEL_NAMES
    expected_sampling_rate_hz: float = Field(default=50000.0, gt=0)
    expected_sequence_length: int | None = Field(default=None, gt=0)
    min_voltage_rms_v: float = Field(default=100.0, ge=0)
    max_voltage_abs_v: float = Field(default=2.0e5, gt=0)
    min_current_rms_a: float = Field(default=0.1, ge=0)
    max_current_abs_a: float = Field(default=5.0e5, gt=0)
    flatline_std_epsilon: float = Field(default=1e-6, gt=0)
    sampling_rate_tolerance_hz: float = Field(default=1e-3, gt=0)


class DatasetValidator:
    """Validates six-channel waveform batches and quarantines corrupted or mislabeled samples."""

    def __init__(self, config: DatasetValidationConfig | None = None) -> None:
        self.config = config or DatasetValidationConfig()

    def validate_dataset(
        self,
        dataset: LoadedWaveformDataset,
        *,
        report_output_path: Path | None = None,
    ) -> tuple[LoadedWaveformDataset, DatasetValidationReport]:
        """Validate all samples and return (valid_subset, DatasetValidationReport)."""
        cfg = self.config
        x = dataset.X_raw
        n_samples = len(dataset.sample_ids)

        checks_applied = [
            "tensor_dimensions_and_six_channels",
            "sampling_frequency_consistency",
            "nan_and_infinity_detection",
            "empty_or_flatline_corrupted_signal_detection",
            "physical_voltage_current_bounds",
            "sample_id_and_label_consistency",
        ]

        # Global shape checks first: if 3D tensor itself isn't (N, T, 6), reject cleanly.
        global_errors: list[str] = []
        if x.ndim != 3:
            global_errors.append(f"Expected 3D waveform tensor (N, T, 6), got shape {list(x.shape)}.")
        elif x.shape[0] != n_samples:
            global_errors.append(
                f"Sample count mismatch: X has {x.shape[0]} rows vs {n_samples} sample_ids."
            )
        elif x.shape[1] == 0:
            global_errors.append("Waveforms have zero time steps (empty signals).")
        elif x.shape[2] != cfg.expected_num_channels:
            global_errors.append(
                f"Expected {cfg.expected_num_channels} channels, got {x.shape[2]}."
            )
        elif cfg.expected_sequence_length is not None and x.shape[1] != cfg.expected_sequence_length:
            global_errors.append(
                f"Sequence length {x.shape[1]} does not match expected {cfg.expected_sequence_length}."
            )

        if tuple(dataset.channel_names) != cfg.expected_channel_names:
            global_errors.append(
                f"Channel names {dataset.channel_names} do not match {cfg.expected_channel_names}."
            )

        if abs(dataset.sampling_rate_hz - cfg.expected_sampling_rate_hz) > cfg.sampling_rate_tolerance_hz:
            global_errors.append(
                f"Dataset sampling rate {dataset.sampling_rate_hz} Hz deviates from expected "
                f"{cfg.expected_sampling_rate_hz} Hz."
            )

        if len(dataset.y_class) != n_samples or len(dataset.y_distance_km) != n_samples:
            global_errors.append("Label arrays y_class/y_distance_km length mismatch with sample_ids.")

        if len(dataset.manifest_df) != n_samples:
            global_errors.append("Manifest row count does not match sample_ids count.")

        if global_errors:
            rejected_all = [
                SampleValidationRecord(
                    sample_id=sid,
                    sample_index=idx,
                    operating_class=(
                        dataset.operating_classes[idx] if idx < len(dataset.operating_classes) else None
                    ),
                    reasons=list(global_errors),
                )
                for idx, sid in enumerate(dataset.sample_ids)
            ]
            report = DatasetValidationReport(
                dataset_name=dataset.dataset_name,
                total_samples=n_samples,
                valid_count=0,
                rejected_count=n_samples,
                expected_sampling_rate_hz=cfg.expected_sampling_rate_hz,
                expected_num_channels=cfg.expected_num_channels,
                valid_sample_ids=[],
                rejected_samples=rejected_all,
                checks_applied=checks_applied,
            )
            if report_output_path is not None:
                self.save_report(report, report_output_path)
            empty_ds = dataset.slice_by_indices([], name_suffix="_empty")
            return empty_ds, report

        seen_ids: set[str] = set()
        valid_indices: list[int] = []
        valid_ids: list[str] = []
        rejected_records: list[SampleValidationRecord] = []

        has_manifest_fs = "sampling_rate_hz" in dataset.manifest_df.columns
        has_manifest_sid = "scenario_id" in dataset.manifest_df.columns
        has_manifest_len = "cable_length_km" in dataset.manifest_df.columns

        for idx in range(n_samples):
            sid = dataset.sample_ids[idx]
            op_str = dataset.operating_classes[idx]
            reasons: list[str] = []

            # 1. Sample ID uniqueness & manifest alignment
            if not sid or sid.strip() == "":
                reasons.append("Empty sample_id.")
            elif sid in seen_ids:
                reasons.append(f"Duplicate sample_id '{sid}'.")
            seen_ids.add(sid)

            if has_manifest_sid and str(dataset.manifest_df["scenario_id"].iloc[idx]) != sid:
                reasons.append("Sample ID does not match manifest scenario_id at same index.")

            if has_manifest_fs:
                row_fs = float(dataset.manifest_df["sampling_rate_hz"].iloc[idx])
                if abs(row_fs - cfg.expected_sampling_rate_hz) > cfg.sampling_rate_tolerance_hz:
                    reasons.append(
                        f"Sample sampling_rate_hz ({row_fs}) mismatches expected ({cfg.expected_sampling_rate_hz})."
                    )

            # 2. Waveform finite & signal quality checks
            wf = x[idx]  # (T, 6)
            if not np.all(np.isfinite(wf)):
                nan_count = int(np.isnan(wf).sum())
                inf_count = int(np.isinf(wf).sum())
                reasons.append(f"Waveform contains non-finite values (NaN={nan_count}, Inf={inf_count}).")
            else:
                if float(np.max(np.abs(wf))) == 0.0:
                    reasons.append("Empty/all-zero waveform signal.")
                else:
                    for ch_idx, ch_name in enumerate(cfg.expected_channel_names):
                        ch = wf[:, ch_idx]
                        ch_std = float(np.std(ch))
                        ch_rms = float(np.sqrt(np.mean(np.square(ch))))
                        ch_peak = float(np.max(np.abs(ch)))
                        if ch_std < cfg.flatline_std_epsilon:
                            reasons.append(
                                f"Channel '{ch_name}' appears flatline/corrupted (std={ch_std:.3e})."
                            )
                        if ch_name.startswith("V"):
                            if ch_rms < cfg.min_voltage_rms_v:
                                reasons.append(
                                    f"Voltage channel '{ch_name}' RMS ({ch_rms:.2f} V) below minimum ({cfg.min_voltage_rms_v} V)."
                                )
                            if ch_peak > cfg.max_voltage_abs_v:
                                reasons.append(
                                    f"Voltage channel '{ch_name}' peak ({ch_peak:.2f} V) exceeds maximum ({cfg.max_voltage_abs_v} V)."
                                )
                        else:
                            if ch_rms < cfg.min_current_rms_a:
                                reasons.append(
                                    f"Current channel '{ch_name}' RMS ({ch_rms:.2f} A) below minimum ({cfg.min_current_rms_a} A)."
                                )
                            if ch_peak > cfg.max_current_abs_a:
                                reasons.append(
                                    f"Current channel '{ch_name}' peak ({ch_peak:.2f} A) exceeds maximum ({cfg.max_current_abs_a} A)."
                                )

            # 3. Label consistency checks
            cls_idx = int(dataset.y_class[idx])
            dist_val = float(dataset.y_distance_km[idx])
            cable_len = (
                float(dataset.manifest_df["cable_length_km"].iloc[idx])
                if has_manifest_len
                else dataset.cable_length_km
            )
            if cls_idx not in INDEX_TO_CLASS:
                reasons.append(f"Invalid y_class index '{cls_idx}'.")
            else:
                expected_op = INDEX_TO_CLASS[cls_idx]
                if op_str != expected_op.value:
                    reasons.append(
                        f"operating_class '{op_str}' mismatches y_class '{expected_op.value}'."
                    )
                if expected_op == OperatingClass.HEALTHY:
                    if not np.isnan(dist_val):
                        reasons.append(f"HEALTHY sample has non-null distance label ({dist_val} km).")
                else:
                    if np.isnan(dist_val):
                        reasons.append(f"Faulted sample ({expected_op.value}) is missing fault distance.")
                    elif not (0.0 < dist_val < cable_len):
                        reasons.append(
                            f"Fault distance ({dist_val} km) outside valid cable span (0, {cable_len} km)."
                        )

            if reasons:
                rejected_records.append(
                    SampleValidationRecord(
                        sample_id=sid,
                        sample_index=idx,
                        operating_class=op_str,
                        reasons=reasons,
                    )
                )
            else:
                valid_indices.append(idx)
                valid_ids.append(sid)

        clean_ds = dataset.slice_by_indices(valid_indices)
        report = DatasetValidationReport(
            dataset_name=dataset.dataset_name,
            total_samples=n_samples,
            valid_count=len(valid_indices),
            rejected_count=len(rejected_records),
            expected_sampling_rate_hz=cfg.expected_sampling_rate_hz,
            expected_num_channels=cfg.expected_num_channels,
            valid_sample_ids=valid_ids,
            rejected_samples=rejected_records,
            checks_applied=checks_applied,
        )
        if report_output_path is not None:
            self.save_report(report, report_output_path)
        return clean_ds, report

    @staticmethod
    def save_report(report: DatasetValidationReport, output_path: Path) -> Path:
        """Persist validation results and rejection reasons as formatted JSON."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(report.model_dump(mode="json"), handle, indent=2)
        return output_path
