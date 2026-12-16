"""API endpoints for Phase 6 dataset management, grouped splitting, balancing, and export."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.api.dependencies import get_app_settings, get_db_session
from src.core.config import AppSettings
from src.dataset import (
    BalancingConfig,
    DatasetBalancer,
    DatasetExportConfig,
    DatasetExporter,
    DatasetLoader,
    DatasetSplitConfig,
    DatasetSplitter,
    ExportedDatasetArtifacts,
)
from src.db.repositories import DatasetRecordRepository
from src.db.schemas import DatasetRecordRead
from src.services import DatasetAppService

router = APIRouter(prefix="/api/v1/datasets", tags=["Dataset Management & Splitting"])


class DatasetManageApiRequest(BaseModel):
    """HTTP payload to split, train-balance, version, and export a dataset."""

    raw_dataset_path: str = Field(min_length=1)
    manifest_path: str | None = None
    dataset_name: str = Field(min_length=1, max_length=120)
    dataset_version: str = Field(default="v1.0.0", min_length=1, max_length=64)
    group_by: Literal["scenario", "parameter_cluster", "auto"] = "auto"
    distance_bin_km: float = Field(default=0.25, gt=0.0)
    balancing_strategy: Literal["none", "oversample", "undersample", "hybrid_target"] = "oversample"
    metadata_format: Literal["csv", "parquet", "both"] = "both"
    random_seed: int = Field(default=42, ge=0)
    persist_to_db: bool = True


@router.post(
    "/manage",
    response_model=ExportedDatasetArtifacts,
    status_code=status.HTTP_200_OK,
    summary="Split, Balance (Train-Only), Version, and Export Dataset",
)
def manage_and_export_dataset(
    payload: DatasetManageApiRequest,
    settings: AppSettings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
) -> ExportedDatasetArtifacts:
    """Load dataset, run anti-leakage grouped split, balance train only, and export release."""
    loader = DatasetLoader()
    raw_path = settings.resolve_path(payload.raw_dataset_path)
    manifest_path = settings.resolve_path(payload.manifest_path) if payload.manifest_path else None
    bundle = loader.load_raw(
        raw_path,
        manifest_path=manifest_path,
        dataset_name=payload.dataset_name,
        default_sampling_rate_hz=settings.simulation.sampling_rate_hz,
        default_cable_length_km=settings.cable.length_km,
    )

    split_cfg = DatasetSplitConfig(
        train_ratio=settings.dataset.train_ratio,
        val_ratio=settings.dataset.val_ratio,
        test_ratio=settings.dataset.test_ratio,
        group_by=payload.group_by,
        distance_bin_km=payload.distance_bin_km,
        random_seed=payload.random_seed,
    )
    split_res = DatasetSplitter(split_cfg).split(bundle)

    bal_cfg = BalancingConfig(
        strategy=payload.balancing_strategy,
        random_seed=payload.random_seed,
        apply_to_splits=("train",),
    )
    balanced_splits, bal_reports = DatasetBalancer(bal_cfg).balance_splits(split_res.splits)

    export_cfg = DatasetExportConfig(
        dataset_name=payload.dataset_name,
        dataset_version=payload.dataset_version,
        metadata_format=payload.metadata_format,
        export_raw_waveforms=True,
        export_processed_waveforms=False,
    )
    exporter = DatasetExporter(settings)
    return exporter.export(
        balanced_splits,
        config=export_cfg,
        split_result=split_res,
        balancing_reports=bal_reports,
        generation_config={
            "split_config": split_cfg.model_dump(mode="json"),
            "balancing_config": bal_cfg.model_dump(mode="json"),
        },
        db_session=session if payload.persist_to_db else None,
    )


@router.get(
    "/records",
    response_model=list[DatasetRecordRead],
    summary="List Registered Dataset Records",
)
def list_dataset_records(
    session: Session = Depends(get_db_session),
) -> list[DatasetRecordRead]:
    """List dataset versions and splits registered in SQLite."""
    records = DatasetRecordRepository(session).list_all()
    return [DatasetRecordRead.model_validate(item) for item in records]


@router.get("", summary="List All Datasets (SQLite + Versioned Releases)")
def list_all_datasets(
    settings: AppSettings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """List all registered SQLite dataset records and discovered Phase 6 release directories."""
    return DatasetAppService(settings).list_datasets(session)


@router.post(
    "/export",
    response_model=ExportedDatasetArtifacts,
    status_code=status.HTTP_200_OK,
    summary="Export Split & Balanced Dataset Release",
)
def export_dataset_release(
    payload: DatasetManageApiRequest,
    settings: AppSettings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
) -> ExportedDatasetArtifacts:
    """Export dataset waveforms as NumPy files and metadata as CSV/Parquet."""
    return DatasetAppService(settings).export_dataset(
        raw_dataset_path=payload.raw_dataset_path,
        dataset_name=payload.dataset_name,
        dataset_version=payload.dataset_version,
        manifest_path=payload.manifest_path,
        group_by=payload.group_by,
        distance_bin_km=payload.distance_bin_km,
        balancing_strategy=payload.balancing_strategy,
        metadata_format=payload.metadata_format,
        random_seed=payload.random_seed,
        persist_to_db=payload.persist_to_db,
        session=session,
    )


@router.get("/{identifier}/statistics", summary="Retrieve Dataset Statistics")
def get_dataset_statistics(
    identifier: str,
    settings: AppSettings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Retrieve class distribution, fault distance coverage, and signal statistics."""
    return DatasetAppService(settings).get_dataset_statistics(identifier, session)


@router.post("/{identifier}/validate", summary="Validate Dataset Waveforms & Schema")
def validate_dataset_target(
    identifier: str,
    settings: AppSettings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Run Phase 5 validation checks on a dataset record or versioned release."""
    return DatasetAppService(settings).validate_dataset(identifier, session)


@router.get("/{identifier}", summary="Retrieve Dataset Information")
def get_dataset_info(
    identifier: str,
    settings: AppSettings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Retrieve dataset metadata, schema, split sizes, and artifact paths."""
    return DatasetAppService(settings).get_dataset_info(identifier, session)
