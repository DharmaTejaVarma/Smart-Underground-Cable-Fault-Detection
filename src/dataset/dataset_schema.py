"""Dataset schemas, validation report models, and loaders for six-channel waveforms."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.core.exceptions import DomainValidationError
from src.dataset.labeling import INDEX_TO_CLASS, OPERATING_CLASS_ORDER
from src.dataset.scenario_builder import FaultScenario
from src.simulation.base import CHANNEL_NAMES, SimulationResult


class SampleValidationRecord(BaseModel):
    """Validation failure record for a single rejected sample."""

    sample_id: str
    sample_index: int
    operating_class: str | None = None
    reasons: list[str] = Field(default_factory=list)


class DatasetValidationReport(BaseModel):
    """Summary of waveform, sampling-rate, and label validation across a dataset."""

    dataset_name: str
    total_samples: int
    valid_count: int
    rejected_count: int
    expected_sampling_rate_hz: float
    expected_num_channels: int = 6
    valid_sample_ids: list[str] = Field(default_factory=list)
    rejected_samples: list[SampleValidationRecord] = Field(default_factory=list)
    checks_applied: list[str] = Field(default_factory=list)
    validated_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class DatasetSchemaMetadata(BaseModel):
    """Descriptive schema metadata linking raw and processed dataset bundles."""

    dataset_name: str
    num_samples: int
    sequence_length: int
    num_channels: int = 6
    channel_names: list[str] = Field(default_factory=lambda: list(CHANNEL_NAMES))
    sampling_rate_hz: float
    class_names: list[str] = Field(
        default_factory=lambda: [op.value for op in OPERATING_CLASS_ORDER]
    )
    raw_data_path: str | None = None
    processed_dir: str | None = None
    manifest_path: str | None = None
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(slots=True)
class LoadedWaveformDataset:
    """In-memory raw six-channel dataset maintaining 1-to-1 sample ID and label linkage."""

    dataset_name: str
    sample_ids: list[str]
    X_raw: np.ndarray  # shape (N, T, 6)
    y_class: np.ndarray  # shape (N,)
    y_distance_km: np.ndarray  # shape (N,), NaN for HEALTHY
    operating_classes: list[str]
    sampling_rate_hz: float
    channel_names: tuple[str, ...]
    manifest_df: pd.DataFrame
    cable_length_km: float = 10.0

    def slice_by_indices(self, indices: np.ndarray | list[int], *, name_suffix: str = "") -> LoadedWaveformDataset:
        """Return a new LoadedWaveformDataset subset preserving order and raw immutability."""
        idx_arr = np.asarray(indices, dtype=np.int64)
        idx_list = idx_arr.tolist()
        sub_manifest = self.manifest_df.iloc[idx_list].reset_index(drop=True).copy()
        return LoadedWaveformDataset(
            dataset_name=f"{self.dataset_name}{name_suffix}",
            sample_ids=[self.sample_ids[i] for i in idx_list],
            X_raw=self.X_raw[idx_arr].copy(),
            y_class=self.y_class[idx_arr].copy(),
            y_distance_km=self.y_distance_km[idx_arr].copy(),
            operating_classes=[self.operating_classes[i] for i in idx_list],
            sampling_rate_hz=self.sampling_rate_hz,
            channel_names=self.channel_names,
            manifest_df=sub_manifest,
            cable_length_km=self.cable_length_km,
        )


def load_generated_dataset(
    dataset_npz_path: str | Path,
    *,
    manifest_csv_path: str | Path | None = None,
    dataset_name: str | None = None,
    default_sampling_rate_hz: float = 50000.0,
    default_cable_length_km: float = 10.0,
) -> LoadedWaveformDataset:
    """Load six-channel raw waveforms and linked labels from Phase 4 dataset artifacts."""
    npz_path = Path(dataset_npz_path)
    if not npz_path.exists():
        raise DomainValidationError(
            f"Dataset archive not found: {npz_path}",
            details={"dataset_npz_path": str(npz_path)},
        )

    with np.load(npz_path, allow_pickle=False) as archive:
        required_keys = {"X", "y_class", "y_distance_km", "scenario_ids"}
        missing = required_keys - set(archive.files)
        if missing:
            raise DomainValidationError(
                f"Dataset archive missing required arrays: {sorted(missing)}",
                details={"missing_keys": sorted(missing)},
            )
        x_raw = np.asarray(archive["X"], dtype=np.float64)
        y_class = np.asarray(archive["y_class"], dtype=np.int64)
        y_dist = np.asarray(archive["y_distance_km"], dtype=np.float64)
        sample_ids = [str(s) for s in archive["scenario_ids"].tolist()]
        ch_names = (
            tuple(str(c) for c in archive["channel_names"].tolist())
            if "channel_names" in archive.files
            else CHANNEL_NAMES
        )

    csv_path = (
        Path(manifest_csv_path)
        if manifest_csv_path is not None
        else npz_path.parent / "accepted_manifest.csv"
    )
    if csv_path.exists():
        manifest_df = pd.read_csv(csv_path)
    else:
        manifest_df = pd.DataFrame(
            {
                "scenario_id": sample_ids,
                "class_index": y_class.tolist(),
                "operating_class": [
                    INDEX_TO_CLASS[int(c)].value if int(c) in INDEX_TO_CLASS else "UNKNOWN"
                    for c in y_class.tolist()
                ],
                "fault_location_km": [
                    None if np.isnan(d) else float(d) for d in y_dist.tolist()
                ],
                "sampling_rate_hz": [default_sampling_rate_hz] * len(sample_ids),
                "cable_length_km": [default_cable_length_km] * len(sample_ids),
            }
        )

    sampling_rate = (
        float(manifest_df["sampling_rate_hz"].iloc[0])
        if ("sampling_rate_hz" in manifest_df.columns and len(manifest_df) > 0)
        else default_sampling_rate_hz
    )
    cable_length = (
        float(manifest_df["cable_length_km"].iloc[0])
        if ("cable_length_km" in manifest_df.columns and len(manifest_df) > 0)
        else default_cable_length_km
    )
    op_classes = (
        [str(v) for v in manifest_df["operating_class"].tolist()]
        if ("operating_class" in manifest_df.columns and len(manifest_df) == len(sample_ids))
        else [
            INDEX_TO_CLASS[int(c)].value if int(c) in INDEX_TO_CLASS else "UNKNOWN"
            for c in y_class.tolist()
        ]
    )

    return LoadedWaveformDataset(
        dataset_name=dataset_name or npz_path.parent.name or "loaded_dataset",
        sample_ids=sample_ids,
        X_raw=x_raw,
        y_class=y_class,
        y_distance_km=y_dist,
        operating_classes=op_classes,
        sampling_rate_hz=sampling_rate,
        channel_names=ch_names,
        manifest_df=manifest_df,
        cable_length_km=cable_length,
    )


def from_simulation_results(
    pairs: list[tuple[FaultScenario, SimulationResult]],
    *,
    dataset_name: str = "simulation_dataset",
) -> LoadedWaveformDataset:
    """Build a LoadedWaveformDataset directly from Phase 2/3 scenario-simulation pairs."""
    if not pairs:
        raise DomainValidationError("Cannot build dataset from an empty list of simulation results.")

    sample_ids: list[str] = []
    tensors: list[np.ndarray] = []
    y_class: list[int] = []
    y_dist: list[float] = []
    op_classes: list[str] = []
    rows: list[dict[str, Any]] = []

    first_fs = pairs[0][1].metadata.sampling_rate_hz
    first_len = pairs[0][0].cable_parameters.length_km

    for scenario, sim_res in pairs:
        sample_ids.append(scenario.scenario_id)
        tensors.append(sim_res.to_array().astype(np.float64))
        y_class.append(scenario.label.class_index)
        y_dist.append(
            float(scenario.label.fault_location_km)
            if scenario.label.fault_location_km is not None
            else np.nan
        )
        op_classes.append(scenario.label.operating_class.value)
        flat = scenario.to_flat_record()
        flat["actual_inception_time_sec"] = sim_res.metadata.actual_inception_time_sec
        flat["backend_name"] = sim_res.metadata.backend_name
        rows.append(flat)

    return LoadedWaveformDataset(
        dataset_name=dataset_name,
        sample_ids=sample_ids,
        X_raw=np.stack(tensors, axis=0),
        y_class=np.asarray(y_class, dtype=np.int64),
        y_distance_km=np.asarray(y_dist, dtype=np.float64),
        operating_classes=op_classes,
        sampling_rate_hz=first_fs,
        channel_names=CHANNEL_NAMES,
        manifest_df=pd.DataFrame(rows),
        cable_length_km=first_len,
    )
