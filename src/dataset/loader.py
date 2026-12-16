"""Dataset loader supporting raw/processed waveforms and sample-ID lookups."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.core.exceptions import DomainValidationError, NotFoundError
from src.dataset.dataset_schema import LoadedWaveformDataset
from src.dataset.labeling import INDEX_TO_CLASS, OPERATING_CLASS_ORDER
from src.simulation.base import CHANNEL_NAMES


@dataclass(slots=True)
class LoadedSample:
    """Single sample resolved by sample_id with linked metadata and waveforms."""

    sample_id: str
    operating_class: str
    class_index: int
    fault_location_km: float | None
    fault_resistance_ohm: float | None
    raw_waveform: np.ndarray | None
    processed_waveform: np.ndarray | None
    metadata: dict[str, Any]


@dataclass(slots=True)
class ManagedDatasetBundle:
    """Unified container holding raw and/or processed waveforms linked 1-to-1 by sample_id."""

    dataset_name: str
    sample_ids: list[str]
    y_class: np.ndarray
    y_distance_km: np.ndarray
    operating_classes: list[str]
    sampling_rate_hz: float
    channel_names: tuple[str, ...]
    manifest_df: pd.DataFrame
    X_raw: np.ndarray | None = None
    X_processed: np.ndarray | None = None
    cable_length_km: float = 10.0
    dataset_version: str = "v1.0.0"
    generation_config: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.X_raw is None and self.X_processed is None:
            raise DomainValidationError(
                "ManagedDatasetBundle requires at least one of X_raw or X_processed."
            )
        n = len(self.sample_ids)
        if self.X_raw is not None and len(self.X_raw) != n:
            raise DomainValidationError("X_raw sample count mismatches sample_ids length.")
        if self.X_processed is not None and len(self.X_processed) != n:
            raise DomainValidationError("X_processed sample count mismatches sample_ids length.")
        if len(self.manifest_df) != n:
            raise DomainValidationError("manifest_df row count mismatches sample_ids length.")

    def class_distribution(self) -> dict[str, int]:
        """Return counts across all six canonical operating classes."""
        counts: dict[str, int] = {op.value: 0 for op in OPERATING_CLASS_ORDER}
        for op in self.operating_classes:
            counts[op] = counts.get(op, 0) + 1
        return counts

    def slice_by_indices(
        self,
        indices: np.ndarray | list[int],
        *,
        name_suffix: str = "",
    ) -> ManagedDatasetBundle:
        """Return an immutable subset preserving raw, processed, and manifest linkage."""
        idx_arr = np.asarray(indices, dtype=np.int64)
        idx_list = idx_arr.tolist()
        sub_manifest = self.manifest_df.iloc[idx_list].reset_index(drop=True).copy()
        return ManagedDatasetBundle(
            dataset_name=f"{self.dataset_name}{name_suffix}",
            sample_ids=[self.sample_ids[i] for i in idx_list],
            y_class=self.y_class[idx_arr].copy(),
            y_distance_km=self.y_distance_km[idx_arr].copy(),
            operating_classes=[self.operating_classes[i] for i in idx_list],
            sampling_rate_hz=self.sampling_rate_hz,
            channel_names=self.channel_names,
            manifest_df=sub_manifest,
            X_raw=self.X_raw[idx_arr].copy() if self.X_raw is not None else None,
            X_processed=self.X_processed[idx_arr].copy() if self.X_processed is not None else None,
            cable_length_km=self.cable_length_km,
            dataset_version=self.dataset_version,
            generation_config=self.generation_config,
        )

    def get_sample_by_id(self, sample_id: str) -> LoadedSample:
        """Retrieve linked metadata and raw/processed waveforms for a specific sample_id."""
        try:
            idx = self.sample_ids.index(sample_id)
        except ValueError as exc:
            raise NotFoundError(
                f"Sample '{sample_id}' was not found in dataset '{self.dataset_name}'.",
                details={"sample_id": sample_id},
            ) from exc

        row = self.manifest_df.iloc[idx].to_dict()
        # Normalize pandas NaN to None for clean JSON/null semantics (especially Healthy samples).
        clean_row = {
            k: (None if (isinstance(v, float) and np.isnan(v)) or pd.isna(v) else v)
            for k, v in row.items()
        }
        dist_val = self.y_distance_km[idx]
        fault_dist = None if np.isnan(dist_val) else float(dist_val)
        raw_res = clean_row.get("fault_resistance_ohm")
        fault_res = float(raw_res) if raw_res is not None else None

        return LoadedSample(
            sample_id=sample_id,
            operating_class=self.operating_classes[idx],
            class_index=int(self.y_class[idx]),
            fault_location_km=fault_dist,
            fault_resistance_ohm=fault_res,
            raw_waveform=self.X_raw[idx].copy() if self.X_raw is not None else None,
            processed_waveform=self.X_processed[idx].copy() if self.X_processed is not None else None,
            metadata=clean_row,
        )

    def to_loaded_waveform_dataset(self, *, use_processed: bool = False) -> LoadedWaveformDataset:
        """Convert bundle to LoadedWaveformDataset for validator/statistics interoperability."""
        arr = self.X_processed if (use_processed and self.X_processed is not None) else self.X_raw
        if arr is None:
            arr = self.X_processed
        assert arr is not None
        return LoadedWaveformDataset(
            dataset_name=self.dataset_name,
            sample_ids=list(self.sample_ids),
            X_raw=arr.copy(),
            y_class=self.y_class.copy(),
            y_distance_km=self.y_distance_km.copy(),
            operating_classes=list(self.operating_classes),
            sampling_rate_hz=self.sampling_rate_hz,
            channel_names=self.channel_names,
            manifest_df=self.manifest_df.copy(),
            cable_length_km=self.cable_length_km,
        )


def _load_manifest_dataframe(
    manifest_path: Path | None,
    *,
    sample_ids: list[str],
    y_class: np.ndarray,
    y_dist: np.ndarray,
    default_fs: float,
    default_len: float,
) -> pd.DataFrame:
    if manifest_path is not None and manifest_path.exists():
        if manifest_path.suffix.lower() == ".parquet":
            df = pd.read_parquet(manifest_path)
        else:
            df = pd.read_csv(manifest_path)
        # Align manifest order to sample_ids if scenario_id / sample_id column exists.
        id_col = "sample_id" if "sample_id" in df.columns else (
            "scenario_id" if "scenario_id" in df.columns else None
        )
        if id_col is not None and len(df) == len(sample_ids):
            if df[id_col].astype(str).tolist() != sample_ids:
                indexed = df.set_index(df[id_col].astype(str))
                df = indexed.loc[sample_ids].reset_index(drop=True)
        return df

    return pd.DataFrame(
        {
            "sample_id": sample_ids,
            "scenario_id": sample_ids,
            "class_index": y_class.tolist(),
            "operating_class": [
                INDEX_TO_CLASS[int(c)].value if int(c) in INDEX_TO_CLASS else "UNKNOWN"
                for c in y_class.tolist()
            ],
            "fault_location_km": [None if np.isnan(d) else float(d) for d in y_dist.tolist()],
            "fault_resistance_ohm": [None] * len(sample_ids),
            "sampling_rate_hz": [default_fs] * len(sample_ids),
            "cable_length_km": [default_len] * len(sample_ids),
        }
    )


class DatasetLoader:
    """Loads raw, processed, or dual waveform datasets and resolves individual sample files."""

    def load_raw(
        self,
        raw_path: str | Path,
        *,
        manifest_path: str | Path | None = None,
        dataset_name: str | None = None,
        default_sampling_rate_hz: float = 50000.0,
        default_cable_length_km: float = 10.0,
    ) -> ManagedDatasetBundle:
        """Load raw waveforms from .npz archive or exported .npy split folder."""
        path = Path(raw_path)
        if not path.exists():
            raise NotFoundError(f"Raw dataset path not found: {path}", details={"path": str(path)})

        if path.is_dir():
            return self._load_exported_folder(
                path,
                dataset_name=dataset_name,
                default_fs=default_sampling_rate_hz,
                default_len=default_cable_length_km,
            )

        with np.load(path, allow_pickle=False) as arc:
            x_key = "X_raw" if "X_raw" in arc.files else "X"
            id_key = "sample_ids" if "sample_ids" in arc.files else "scenario_ids"
            if x_key not in arc.files or id_key not in arc.files:
                raise DomainValidationError(
                    f"Archive {path} missing required waveform/id arrays.",
                    details={"available_keys": list(arc.files)},
                )
            x_raw = np.asarray(arc[x_key], dtype=np.float64)
            y_class = np.asarray(arc["y_class"], dtype=np.int64)
            y_dist = np.asarray(arc["y_distance_km"], dtype=np.float64)
            sample_ids = [str(s) for s in arc[id_key].tolist()]
            ch_names = (
                tuple(str(c) for c in arc["channel_names"].tolist())
                if "channel_names" in arc.files
                else CHANNEL_NAMES
            )

        resolved_manifest = (
            Path(manifest_path)
            if manifest_path is not None
            else (
                path.parent / "raw_manifest.csv"
                if (path.parent / "raw_manifest.csv").exists()
                else path.parent / "accepted_manifest.csv"
            )
        )
        df = _load_manifest_dataframe(
            resolved_manifest,
            sample_ids=sample_ids,
            y_class=y_class,
            y_dist=y_dist,
            default_fs=default_sampling_rate_hz,
            default_len=default_cable_length_km,
        )
        fs = (
            float(df["sampling_rate_hz"].iloc[0])
            if ("sampling_rate_hz" in df.columns and len(df) > 0)
            else default_sampling_rate_hz
        )
        cable_len = (
            float(df["cable_length_km"].iloc[0])
            if ("cable_length_km" in df.columns and len(df) > 0)
            else default_cable_length_km
        )
        op_classes = [
            INDEX_TO_CLASS[int(c)].value if int(c) in INDEX_TO_CLASS else "UNKNOWN"
            for c in y_class.tolist()
        ]
        return ManagedDatasetBundle(
            dataset_name=dataset_name or path.parent.name,
            sample_ids=sample_ids,
            y_class=y_class,
            y_distance_km=y_dist,
            operating_classes=op_classes,
            sampling_rate_hz=fs,
            channel_names=ch_names,
            manifest_df=df,
            X_raw=x_raw,
            X_processed=None,
            cable_length_km=cable_len,
        )

    def load_processed(
        self,
        processed_path: str | Path,
        *,
        manifest_path: str | Path | None = None,
        dataset_name: str | None = None,
        default_sampling_rate_hz: float = 50000.0,
        default_cable_length_km: float = 10.0,
    ) -> ManagedDatasetBundle:
        """Load processed waveforms (and raw segments if embedded) from .npz or exported folder."""
        path = Path(processed_path)
        if not path.exists():
            raise NotFoundError(
                f"Processed dataset path not found: {path}", details={"path": str(path)}
            )

        if path.is_dir():
            return self._load_exported_folder(
                path,
                dataset_name=dataset_name,
                default_fs=default_sampling_rate_hz,
                default_len=default_cable_length_km,
            )

        with np.load(path, allow_pickle=False) as arc:
            x_proc = np.asarray(arc["X"], dtype=np.float64)
            x_raw = (
                np.asarray(arc["X_raw_segment"], dtype=np.float64)
                if "X_raw_segment" in arc.files
                else None
            )
            id_key = "sample_ids" if "sample_ids" in arc.files else "scenario_ids"
            sample_ids = [str(s) for s in arc[id_key].tolist()]
            y_class = np.asarray(arc["y_class"], dtype=np.int64)
            y_dist = np.asarray(arc["y_distance_km"], dtype=np.float64)
            ch_names = (
                tuple(str(c) for c in arc["channel_names"].tolist())
                if "channel_names" in arc.files
                else CHANNEL_NAMES
            )

        resolved_manifest = (
            Path(manifest_path)
            if manifest_path is not None
            else path.parent.parent / "reports" / "split_manifest.csv"
        )
        df = _load_manifest_dataframe(
            resolved_manifest if resolved_manifest.exists() else None,
            sample_ids=sample_ids,
            y_class=y_class,
            y_dist=y_dist,
            default_fs=default_sampling_rate_hz,
            default_len=default_cable_length_km,
        )
        # If loaded from split_manifest containing all splits, filter strictly to this split's sample_ids.
        if "sample_id" in df.columns and len(df) != len(sample_ids):
            df = df[df["sample_id"].astype(str).isin(sample_ids)].reset_index(drop=True)
            if len(df) == len(sample_ids) and df["sample_id"].astype(str).tolist() != sample_ids:
                df = df.set_index(df["sample_id"].astype(str)).loc[sample_ids].reset_index(drop=True)

        op_classes = [
            INDEX_TO_CLASS[int(c)].value if int(c) in INDEX_TO_CLASS else "UNKNOWN"
            for c in y_class.tolist()
        ]
        fs = (
            float(df["sampling_rate_hz"].iloc[0])
            if ("sampling_rate_hz" in df.columns and len(df) > 0)
            else default_sampling_rate_hz
        )
        cable_len = (
            float(df["cable_length_km"].iloc[0])
            if ("cable_length_km" in df.columns and len(df) > 0)
            else default_cable_length_km
        )
        return ManagedDatasetBundle(
            dataset_name=dataset_name or path.stem,
            sample_ids=sample_ids,
            y_class=y_class,
            y_distance_km=y_dist,
            operating_classes=op_classes,
            sampling_rate_hz=fs,
            channel_names=ch_names,
            manifest_df=df,
            X_raw=x_raw,
            X_processed=x_proc,
            cable_length_km=cable_len,
        )

    def _load_exported_folder(
        self,
        folder: Path,
        *,
        dataset_name: str | None,
        default_fs: float,
        default_len: float,
    ) -> ManagedDatasetBundle:
        """Load an exported Phase 6 split folder containing .npy arrays and CSV/Parquet metadata."""
        meta_parquet = folder / "metadata.parquet"
        meta_csv = folder / "metadata.csv"
        if meta_parquet.exists():
            df = pd.read_parquet(meta_parquet)
        elif meta_csv.exists():
            df = pd.read_csv(meta_csv)
        else:
            raise NotFoundError(f"No metadata.csv or metadata.parquet found in {folder}.")

        id_col = "sample_id" if "sample_id" in df.columns else "scenario_id"
        sample_ids = [str(v) for v in df[id_col].tolist()]
        y_class = np.load(folder / "labels_class.npy")
        y_dist = np.load(folder / "labels_distance_km.npy")
        raw_npy = folder / "waveforms_raw.npy"
        proc_npy = folder / "waveforms_processed.npy"
        x_raw = np.load(raw_npy) if raw_npy.exists() else None
        x_proc = np.load(proc_npy) if proc_npy.exists() else None
        op_classes = [
            INDEX_TO_CLASS[int(c)].value if int(c) in INDEX_TO_CLASS else "UNKNOWN"
            for c in y_class.tolist()
        ]
        return ManagedDatasetBundle(
            dataset_name=dataset_name or folder.name,
            sample_ids=sample_ids,
            y_class=y_class.astype(np.int64),
            y_distance_km=y_dist.astype(np.float64),
            operating_classes=op_classes,
            sampling_rate_hz=(
                float(df["sampling_rate_hz"].iloc[0])
                if ("sampling_rate_hz" in df.columns and len(df) > 0)
                else default_fs
            ),
            channel_names=CHANNEL_NAMES,
            manifest_df=df,
            X_raw=x_raw,
            X_processed=x_proc,
            cable_length_km=(
                float(df["cable_length_km"].iloc[0])
                if ("cable_length_km" in df.columns and len(df) > 0)
                else default_len
            ),
        )

    @staticmethod
    def from_loaded_waveform_dataset(
        ds: LoadedWaveformDataset,
        *,
        processed_waveforms: np.ndarray | None = None,
        dataset_version: str = "v1.0.0",
        generation_config: dict[str, Any] | None = None,
    ) -> ManagedDatasetBundle:
        """Wrap a LoadedWaveformDataset into a ManagedDatasetBundle."""
        return ManagedDatasetBundle(
            dataset_name=ds.dataset_name,
            sample_ids=list(ds.sample_ids),
            y_class=ds.y_class.copy(),
            y_distance_km=ds.y_distance_km.copy(),
            operating_classes=list(ds.operating_classes),
            sampling_rate_hz=ds.sampling_rate_hz,
            channel_names=ds.channel_names,
            manifest_df=ds.manifest_df.copy(),
            X_raw=ds.X_raw.copy(),
            X_processed=processed_waveforms.copy() if processed_waveforms is not None else None,
            cable_length_km=ds.cable_length_km,
            dataset_version=dataset_version,
            generation_config=generation_config,
        )

    @staticmethod
    def read_sample_from_disk(
        sample_id: str,
        *,
        manifest_path: str | Path,
        raw_samples_dir: str | Path | None = None,
        processed_npz_path: str | Path | None = None,
    ) -> LoadedSample:
        """Read metadata and waveform file(s) directly for a single sample_id."""
        m_path = Path(manifest_path)
        if not m_path.exists():
            raise NotFoundError(f"Manifest file not found: {m_path}")
        df = pd.read_parquet(m_path) if m_path.suffix.lower() == ".parquet" else pd.read_csv(m_path)

        id_col = "sample_id" if "sample_id" in df.columns else "scenario_id"
        matches = df[df[id_col].astype(str) == sample_id]
        if matches.empty:
            raise NotFoundError(
                f"Sample ID '{sample_id}' not found in manifest {m_path}.",
                details={"sample_id": sample_id},
            )
        row = matches.iloc[0].to_dict()
        clean_row = {
            k: (None if (isinstance(v, float) and np.isnan(v)) or pd.isna(v) else v)
            for k, v in row.items()
        }

        raw_wf: np.ndarray | None = None
        if raw_samples_dir is not None:
            candidate = Path(raw_samples_dir) / f"{sample_id}.npz"
            if candidate.exists():
                with np.load(candidate, allow_pickle=False) as arc:
                    raw_wf = np.asarray(arc["waveforms"], dtype=np.float64)
        elif clean_row.get("waveform_file"):
            wf_path = Path(str(clean_row["waveform_file"]))
            if wf_path.exists():
                with np.load(wf_path, allow_pickle=False) as arc:
                    raw_wf = np.asarray(arc["waveforms"], dtype=np.float64)

        proc_wf: np.ndarray | None = None
        if processed_npz_path is not None and Path(processed_npz_path).exists():
            with np.load(processed_npz_path, allow_pickle=False) as arc:
                id_key = "sample_ids" if "sample_ids" in arc.files else "scenario_ids"
                sids = [str(s) for s in arc[id_key].tolist()]
                if sample_id in sids:
                    pos = sids.index(sample_id)
                    proc_wf = np.asarray(arc["X"][pos], dtype=np.float64)

        cls_idx = int(clean_row["class_index"])
        op_cls = str(clean_row["operating_class"])
        dist = clean_row.get("fault_location_km")
        res = clean_row.get("fault_resistance_ohm")
        return LoadedSample(
            sample_id=sample_id,
            operating_class=op_cls,
            class_index=cls_idx,
            fault_location_km=None if dist is None else float(dist),
            fault_resistance_ohm=None if res is None else float(res),
            raw_waveform=raw_wf,
            processed_waveform=proc_wf,
            metadata=clean_row,
        )
