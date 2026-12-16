"""Service layer for dataset discovery, metadata, statistics, validation, and export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from sqlalchemy.orm import Session

from src.core.config import AppSettings, get_settings
from src.core.exceptions import DomainValidationError, NotFoundError
from src.dataset import (
    BalancingConfig,
    DatasetBalancer,
    DatasetExportConfig,
    DatasetExporter,
    DatasetLoader,
    DatasetSplitConfig,
    DatasetSplitter,
    DatasetValidator,
    ExportedDatasetArtifacts,
    compute_dataset_statistics,
    load_generated_dataset,
)
from src.db.repositories import DatasetRecordRepository
from src.db.schemas import DatasetRecordRead


class DatasetAppService:
    """Provides unified catalog lookup, statistics, validation, and export over SQLite & files."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()

    @staticmethod
    def _resolve_split_dir(release_dir: Path, split_name: str) -> Path:
        """Resolve split directory for Phase 6 (`splits/val`) or offline `datasets/processed/` (`validation`)."""
        legacy_dir = release_dir / "splits" / split_name
        if legacy_dir.exists():
            return legacy_dir
        alt_name = {"train": "train", "val": "validation", "test": "test"}.get(split_name, split_name)
        alt_dir = release_dir / alt_name
        return alt_dir if alt_dir.exists() else legacy_dir

    def _discover_release_dirs(self) -> list[dict[str, Any]]:
        """Discover offline processed datasets (`datasets/processed`) and Phase 6 releases."""
        candidate_manifests: list[Path] = []
        offline_manifest = self.settings.resolve_path("datasets/processed") / "version_manifest.json"
        if offline_manifest.exists():
            candidate_manifests.append(offline_manifest)

        releases_root = self.settings.resolve_path(self.settings.dataset.processed_dir) / "releases"
        if releases_root.exists():
            for pattern in ("*/*/version_manifest.json", "*/*/version_info.json"):
                candidate_manifests.extend(sorted(releases_root.glob(pattern)))

        discovered: list[dict[str, Any]] = []
        seen_dirs: set[Path] = set()
        for version_file in candidate_manifests:
            ver_dir = version_file.parent.resolve()
            if ver_dir in seen_dirs:
                continue
            seen_dirs.add(ver_dir)
            try:
                v_info = json.loads(version_file.read_text(encoding="utf-8"))
                discovered.append(
                    {
                        "source": "offline_dataset" if version_file == offline_manifest else "release_dir",
                        "identifier": f"{v_info.get('dataset_name')}:{v_info.get('dataset_version')}",
                        "dataset_name": v_info.get("dataset_name", ver_dir.parent.name),
                        "dataset_version": v_info.get("dataset_version", ver_dir.name),
                        "split_sizes": v_info.get("split_sizes", {}),
                        "total_samples": sum(int(v) for v in (v_info.get("split_sizes") or {}).values()),
                        "release_dir": str(ver_dir),
                        "created_at_utc": v_info.get("created_at_utc"),
                    }
                )
            except Exception:
                continue
        return discovered

    def list_datasets(self, session: Session) -> dict[str, Any]:
        """List SQLite dataset records alongside discovered versioned Phase 6 releases."""
        records = [
            DatasetRecordRead.model_validate(item).model_dump(mode="json")
            for item in DatasetRecordRepository(session).list_all()
        ]
        releases = self._discover_release_dirs()
        return {
            "sqlite_records": records,
            "versioned_releases": releases,
        }

    def _resolve_dataset_target(
        self,
        identifier: str,
        session: Session,
    ) -> tuple[str, Any]:
        """Resolve integer SQLite ID, SQLite dataset name, or release identifier/path."""
        repo = DatasetRecordRepository(session)
        if identifier.isdigit():
            rec = repo.get_by_id(int(identifier))
            if rec is not None:
                return "sqlite", rec

        rec_by_name = repo.get_by_name(identifier)
        if rec_by_name is not None:
            return "sqlite", rec_by_name

        for rel in self._discover_release_dirs():
            if identifier in (
                rel["identifier"],
                rel["dataset_name"],
                rel["release_dir"],
            ):
                return "release", rel

        candidate = self.settings.resolve_path(identifier)
        if candidate.exists():
            return "path", candidate

        raise NotFoundError(
            f"Dataset '{identifier}' not found in SQLite or versioned releases.",
            details={"identifier": identifier},
        )

    def get_dataset_info(self, identifier: str, session: Session) -> dict[str, Any]:
        """Retrieve comprehensive metadata and split manifest details for a dataset."""
        kind, obj = self._resolve_dataset_target(identifier, session)
        if kind == "sqlite":
            rec = DatasetRecordRead.model_validate(obj).model_dump(mode="json")
            file_path = Path(rec["file_path"])
            return {
                "kind": "sqlite_record",
                "record": rec,
                "file_exists": file_path.exists(),
            }
        if kind == "release":
            rel_dir = Path(obj["release_dir"])
            vm_path = rel_dir / "version_manifest.json"
            vi_path = rel_dir / "version_info.json"
            version_info = (
                json.loads(vm_path.read_text(encoding="utf-8"))
                if vm_path.exists()
                else json.loads(vi_path.read_text(encoding="utf-8"))
            )
            gen_cfg = (
                json.loads((rel_dir / "generation_config.json").read_text(encoding="utf-8"))
                if (rel_dir / "generation_config.json").exists()
                else version_info.get("generation_config")
            )
            ds_rep = (
                json.loads((rel_dir / "dataset_report.json").read_text(encoding="utf-8"))
                if (rel_dir / "dataset_report.json").exists()
                else None
            )
            return {
                "kind": "versioned_release",
                "release_dir": str(rel_dir),
                "version_info": version_info,
                "generation_config": gen_cfg,
                "dataset_report": ds_rep,
            }
        return {
            "kind": "filesystem_path",
            "path": str(obj),
            "exists": Path(obj).exists(),
        }

    def get_dataset_statistics(self, identifier: str, session: Session) -> dict[str, Any]:
        """Load actual waveforms and compute real class distribution and signal statistics."""
        kind, obj = self._resolve_dataset_target(identifier, session)
        loader = DatasetLoader()

        if kind == "release":
            rel_dir = Path(obj["release_dir"])
            rep_file = rel_dir / "dataset_report.json"
            if rep_file.exists():
                return json.loads(rep_file.read_text(encoding="utf-8"))
            bundle = loader.load_raw(self._resolve_split_dir(rel_dir, "train"), dataset_name=obj["dataset_name"])
            return {
                "dataset_name": bundle.dataset_name,
                "split": "train",
                "class_distribution": bundle.class_distribution(),
                "num_samples": len(bundle.sample_ids),
            }

        target_path = Path(obj.file_path) if kind == "sqlite" else Path(obj)
        if not target_path.exists():
            raise NotFoundError(f"Dataset file path does not exist: {target_path}")

        if target_path.is_dir():
            if (target_path / "version_manifest.json").exists() or (target_path / "version_info.json").exists():
                rep_file = target_path / "dataset_report.json"
                if rep_file.exists():
                    return json.loads(rep_file.read_text(encoding="utf-8"))
            bundle = loader.load_raw(target_path)
            arr = bundle.X_processed if bundle.X_processed is not None else bundle.X_raw
            assert arr is not None
            return {
                "dataset_name": bundle.dataset_name,
                "num_samples": len(bundle.sample_ids),
                "shape": list(arr.shape),
                "class_distribution": bundle.class_distribution(),
                "fault_distance_stats": {
                    "min_km": float(np.nanmin(bundle.y_distance_km)) if not np.all(np.isnan(bundle.y_distance_km)) else None,
                    "max_km": float(np.nanmax(bundle.y_distance_km)) if not np.all(np.isnan(bundle.y_distance_km)) else None,
                },
            }

        if target_path.suffix.lower() == ".npz":
            loaded = load_generated_dataset(
                target_path,
                default_sampling_rate_hz=self.settings.simulation.sampling_rate_hz,
                default_cable_length_km=self.settings.cable.length_km,
            )
            stats = compute_dataset_statistics(loaded)
            return stats.model_dump(mode="json")

        raise DomainValidationError(
            f"Unsupported dataset format for statistical analysis: '{target_path.suffix}'."
        )

    def validate_dataset(self, identifier: str, session: Session) -> dict[str, Any]:
        """Run Phase 5 DatasetValidator on a dataset path or release split."""
        kind, obj = self._resolve_dataset_target(identifier, session)
        validator = DatasetValidator()
        if kind == "release":
            rel_dir = Path(obj["release_dir"])
            splits_summary: dict[str, Any] = {}
            for sp in ("train", "val", "test"):
                sp_dir = self._resolve_split_dir(rel_dir, sp)
                if sp_dir.exists():
                    bundle = DatasetLoader().load_raw(sp_dir)
                    arr = bundle.X_raw if bundle.X_raw is not None else bundle.X_processed
                    assert arr is not None
                    from src.dataset.dataset_schema import LoadedWaveformDataset

                    ds = LoadedWaveformDataset(
                        dataset_name=f"{obj['dataset_name']}_{sp}",
                        sample_ids=bundle.sample_ids,
                        X_raw=arr,
                        y_class=bundle.y_class,
                        y_distance_km=bundle.y_distance_km,
                        operating_classes=bundle.operating_classes,
                        sampling_rate_hz=bundle.sampling_rate_hz,
                        channel_names=bundle.channel_names,
                        manifest_df=bundle.manifest_df,
                        cable_length_km=bundle.cable_length_km,
                    )
                    _, report = validator.validate_dataset(ds)
                    splits_summary[sp] = report.model_dump(mode="json")
            return {"kind": "release_validation", "splits": splits_summary}

        target_path = Path(obj.file_path) if kind == "sqlite" else Path(obj)
        loaded = load_generated_dataset(
            target_path,
            default_sampling_rate_hz=self.settings.simulation.sampling_rate_hz,
            default_cable_length_km=self.settings.cable.length_km,
        )
        _, val_report = validator.validate_dataset(loaded)
        stats_report = compute_dataset_statistics(loaded)
        return {
            "kind": "npz_validation",
            "validation_report": val_report.model_dump(mode="json"),
            "statistics_report": stats_report.model_dump(mode="json"),
        }

    def export_dataset(
        self,
        *,
        raw_dataset_path: str,
        dataset_name: str,
        dataset_version: str = "v1.0.0",
        manifest_path: str | None = None,
        group_by: Literal["scenario", "parameter_cluster", "auto"] = "auto",
        distance_bin_km: float = 0.25,
        balancing_strategy: Literal["none", "oversample", "undersample", "hybrid_target"] = "oversample",
        metadata_format: Literal["csv", "parquet", "both"] = "both",
        random_seed: int = 42,
        persist_to_db: bool = True,
        session: Session | None = None,
    ) -> ExportedDatasetArtifacts:
        """Split, train-balance, and export a dataset release in CSV/Parquet + NumPy formats."""
        loader = DatasetLoader()
        raw_path = self.settings.resolve_path(raw_dataset_path)
        resolved_manifest = self.settings.resolve_path(manifest_path) if manifest_path else None
        bundle = loader.load_raw(
            raw_path,
            manifest_path=resolved_manifest,
            dataset_name=dataset_name,
            default_sampling_rate_hz=self.settings.simulation.sampling_rate_hz,
            default_cable_length_km=self.settings.cable.length_km,
        )
        split_cfg = DatasetSplitConfig(
            train_ratio=self.settings.dataset.train_ratio,
            val_ratio=self.settings.dataset.val_ratio,
            test_ratio=self.settings.dataset.test_ratio,
            group_by=group_by,
            distance_bin_km=distance_bin_km,
            random_seed=random_seed,
        )
        split_res = DatasetSplitter(split_cfg).split(bundle)
        bal_cfg = BalancingConfig(
            strategy=balancing_strategy,
            random_seed=random_seed,
            apply_to_splits=("train",),
        )
        balanced_splits, bal_reports = DatasetBalancer(bal_cfg).balance_splits(split_res.splits)
        export_cfg = DatasetExportConfig(
            dataset_name=dataset_name,
            dataset_version=dataset_version,
            metadata_format=metadata_format,
            export_raw_waveforms=True,
            export_processed_waveforms=bundle.X_processed is not None,
        )
        return DatasetExporter(self.settings).export(
            balanced_splits,
            config=export_cfg,
            split_result=split_res,
            balancing_reports=bal_reports,
            generation_config={
                "split_config": split_cfg.model_dump(mode="json"),
                "balancing_config": bal_cfg.model_dump(mode="json"),
            },
            db_session=session if persist_to_db else None,
        )
