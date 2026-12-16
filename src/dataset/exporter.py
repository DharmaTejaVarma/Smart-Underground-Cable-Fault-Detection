"""Versioned dataset exporter storing NumPy waveform arrays, CSV/Parquet metadata, and manifests."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.core.config import AppSettings, get_settings
from src.core.logging import get_logger
from src.dataset.balancer import BalancingReport
from src.dataset.loader import ManagedDatasetBundle
from src.dataset.splitter import DatasetSplitResult
from src.dataset.statistics import ComprehensiveDatasetReport, generate_dataset_report
from src.db.repositories import CableProfileRepository, DatasetRecordRepository
from src.db.schemas import DatasetRecordCreate

logger = get_logger("dataset.exporter")


class DatasetExportConfig(BaseModel):
    """Export format and versioning settings."""

    dataset_name: str = Field(min_length=1, max_length=120)
    dataset_version: str = Field(min_length=1, max_length=64, default="v1.0.0")
    metadata_format: Literal["csv", "parquet", "both"] = "both"
    waveform_dtype: Literal["float32", "float64"] = "float32"
    export_raw_waveforms: bool = True
    export_processed_waveforms: bool = True


class DatasetVersionMetadata(BaseModel):
    """Versioned dataset release manifest capturing generation config and split stats."""

    dataset_name: str
    dataset_version: str
    version_hash: str
    metadata_format: Literal["csv", "parquet", "both"]
    split_sizes: dict[str, int]
    class_distribution_by_split: dict[str, dict[str, int]]
    leakage_check_passed: bool
    balancing_reports: dict[str, dict[str, Any]] = Field(default_factory=dict)
    generation_config: dict[str, Any] = Field(default_factory=dict)
    split_files: dict[str, dict[str, str | None]] = Field(default_factory=dict)
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ExportedDatasetArtifacts(BaseModel):
    """File paths and metadata produced by DatasetExporter.export()."""

    export_dir: str
    version_manifest_json: str
    generation_config_yaml: str
    split_manifest_csv: str | None
    split_manifest_parquet: str | None
    dataset_report_json: str
    split_paths: dict[str, dict[str, str | None]]
    version_metadata: DatasetVersionMetadata
    dataset_report: ComprehensiveDatasetReport
    registered_in_sqlite: bool = False


class DatasetExporter:
    """Exports train/val/test splits as NumPy .npy arrays and CSV/Parquet metadata."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()

    def export(
        self,
        splits: dict[str, ManagedDatasetBundle],
        *,
        config: DatasetExportConfig,
        split_result: DatasetSplitResult | None = None,
        balancing_reports: dict[str, BalancingReport] | None = None,
        generation_config: dict[str, Any] | None = None,
        output_root: Path | None = None,
        db_session: Session | None = None,
    ) -> ExportedDatasetArtifacts:
        """Persist versioned splits (.npy + CSV/Parquet), split manifests, and dataset report."""
        base_root = output_root or (
            self.settings.resolve_path(self.settings.dataset.processed_dir) / "releases"
        )
        export_dir = base_root / config.dataset_name / config.dataset_version
        splits_dir = export_dir / "splits"
        manifests_dir = export_dir / "manifests"
        splits_dir.mkdir(parents=True, exist_ok=True)
        manifests_dir.mkdir(parents=True, exist_ok=True)

        dtype = np.float32 if config.waveform_dtype == "float32" else np.float64
        split_paths: dict[str, dict[str, str | None]] = {}
        class_dist_by_split: dict[str, dict[str, int]] = {}
        split_sizes: dict[str, int] = {}
        combined_manifest_rows: list[pd.DataFrame] = []

        for split_name, bundle in splits.items():
            sp_dir = splits_dir / split_name
            sp_dir.mkdir(parents=True, exist_ok=True)
            sp_files: dict[str, str | None] = {}

            if config.export_raw_waveforms and bundle.X_raw is not None:
                raw_npy = sp_dir / "waveforms_raw.npy"
                np.save(raw_npy, bundle.X_raw.astype(dtype))
                sp_files["waveforms_raw_npy"] = str(raw_npy)

            if config.export_processed_waveforms and bundle.X_processed is not None:
                proc_npy = sp_dir / "waveforms_processed.npy"
                np.save(proc_npy, bundle.X_processed.astype(dtype))
                sp_files["waveforms_processed_npy"] = str(proc_npy)

            cls_npy = sp_dir / "labels_class.npy"
            dist_npy = sp_dir / "labels_distance_km.npy"
            np.save(cls_npy, bundle.y_class.astype(np.int64))
            np.save(dist_npy, bundle.y_distance_km.astype(np.float32))
            sp_files["labels_class_npy"] = str(cls_npy)
            sp_files["labels_distance_km_npy"] = str(dist_npy)

            df_meta = bundle.manifest_df.copy()
            if "sample_id" not in df_meta.columns:
                df_meta.insert(0, "sample_id", bundle.sample_ids)
            df_meta["split"] = split_name
            combined_manifest_rows.append(df_meta)

            if config.metadata_format in ("csv", "both"):
                csv_file = sp_dir / "metadata.csv"
                df_meta.to_csv(csv_file, index=False)
                sp_files["metadata_csv"] = str(csv_file)
            if config.metadata_format in ("parquet", "both"):
                pq_file = sp_dir / "metadata.parquet"
                df_meta.to_parquet(pq_file, index=False)
                sp_files["metadata_parquet"] = str(pq_file)

            split_paths[split_name] = sp_files
            split_sizes[split_name] = len(bundle.sample_ids)
            class_dist_by_split[split_name] = bundle.class_distribution()

        # Save unified split manifest (using split_result.split_manifest_df if provided, else combined).
        if split_result is not None and not balancing_reports:
            full_split_manifest = split_result.split_manifest_df
        else:
            full_split_manifest = pd.concat(combined_manifest_rows, ignore_index=True)

        split_manifest_csv: Path | None = None
        split_manifest_parquet: Path | None = None
        if config.metadata_format in ("csv", "both"):
            split_manifest_csv = manifests_dir / "split_manifest.csv"
            full_split_manifest.to_csv(split_manifest_csv, index=False)
        if config.metadata_format in ("parquet", "both"):
            split_manifest_parquet = manifests_dir / "split_manifest.parquet"
            full_split_manifest.to_parquet(split_manifest_parquet, index=False)

        # Persist generation configuration YAML.
        gen_cfg_payload = dict(generation_config or {})
        gen_cfg_payload["export_config"] = config.model_dump(mode="json")
        gen_cfg_yaml = export_dir / "generation_config.yaml"
        with gen_cfg_yaml.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(gen_cfg_payload, handle, sort_keys=False)

        # Compute deterministic version hash.
        hash_payload = {
            "dataset_name": config.dataset_name,
            "dataset_version": config.dataset_version,
            "split_sizes": split_sizes,
            "sample_ids": {s: b.sample_ids for s, b in splits.items()},
            "generation_config": gen_cfg_payload,
        }
        version_hash = hashlib.sha256(
            json.dumps(hash_payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()

        leakage_ok = split_result.leakage_check_passed if split_result is not None else True
        report_path = export_dir / "dataset_report.json"
        dataset_report = generate_dataset_report(
            splits,
            dataset_name=config.dataset_name,
            dataset_version=config.dataset_version,
            leakage_check_passed=leakage_ok,
            balancing_reports=balancing_reports,
            generation_config=gen_cfg_payload,
            output_path=report_path,
        )

        version_meta = DatasetVersionMetadata(
            dataset_name=config.dataset_name,
            dataset_version=config.dataset_version,
            version_hash=version_hash,
            metadata_format=config.metadata_format,
            split_sizes=split_sizes,
            class_distribution_by_split=class_dist_by_split,
            leakage_check_passed=leakage_ok,
            balancing_reports=(
                {k: v.model_dump(mode="json") for k, v in balancing_reports.items()}
                if balancing_reports
                else {}
            ),
            generation_config=gen_cfg_payload,
            split_files=split_paths,
        )
        version_manifest_path = export_dir / "version_manifest.json"
        with version_manifest_path.open("w", encoding="utf-8") as handle:
            json.dump(version_meta.model_dump(mode="json"), handle, indent=2)

        registered_sqlite = False
        if db_session is not None:
            active_profiles = CableProfileRepository(db_session).list_active()
            if active_profiles:
                ds_repo = DatasetRecordRepository(db_session)
                for split_name, bundle in splits.items():
                    unique_name = f"{config.dataset_name}_{config.dataset_version}_{split_name}"
                    if ds_repo.get_by_name(unique_name) is None:
                        primary_file = (
                            split_paths[split_name].get("waveforms_processed_npy")
                            or split_paths[split_name].get("waveforms_raw_npy")
                            or split_paths[split_name]["labels_class_npy"]
                        )
                        assert primary_file is not None
                        ds_repo.create_from_schema(
                            DatasetRecordCreate(
                                name=unique_name,
                                cable_profile_id=active_profiles[0].id,
                                split_type=split_name.upper(),  # type: ignore[arg-type]
                                file_path=primary_file,
                                file_format="npy",
                                num_samples=len(bundle.sample_ids),
                                feature_dim=len(bundle.channel_names),
                                class_distribution_json=bundle.class_distribution(),
                                metadata_json={
                                    "dataset_version": config.dataset_version,
                                    "version_hash": version_hash,
                                    "export_dir": str(export_dir),
                                    "split_files": split_paths[split_name],
                                    "generation_config": gen_cfg_payload,
                                },
                            )
                        )
                registered_sqlite = True

        logger.info(
            "Exported versioned dataset '%s@%s' to %s (sizes=%s)",
            config.dataset_name,
            config.dataset_version,
            export_dir,
            split_sizes,
        )
        return ExportedDatasetArtifacts(
            export_dir=str(export_dir),
            version_manifest_json=str(version_manifest_path),
            generation_config_yaml=str(gen_cfg_yaml),
            split_manifest_csv=str(split_manifest_csv) if split_manifest_csv else None,
            split_manifest_parquet=(
                str(split_manifest_parquet) if split_manifest_parquet else None
            ),
            dataset_report_json=str(report_path),
            split_paths=split_paths,
            version_metadata=version_meta,
            dataset_report=dataset_report,
            registered_in_sqlite=registered_sqlite,
        )
