"""API endpoints for Phase 5 waveform preprocessing and dataset validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.api.dependencies import get_app_settings, get_db_session
from src.core.config import AppSettings
from src.dataset import (
    DatasetStatisticsReport,
    DatasetValidationReport,
    load_generated_dataset,
)
from src.preprocessing import (
    FilterConfig,
    NormalizationConfig,
    PreprocessingPipeline,
    PreprocessingPipelineConfig,
    SegmentationConfig,
    WaveletDenoisingConfig,
)

router = APIRouter(prefix="/api/v1/preprocessing", tags=["Preprocessing & Validation"])


class PreprocessingRunApiRequest(BaseModel):
    """HTTP payload to validate and preprocess a generated six-channel dataset."""

    dataset_npz_path: str = Field(min_length=1)
    manifest_csv_path: str | None = None
    dataset_name: str | None = None
    filter_enabled: bool = True
    filter_type: Literal["lowpass", "highpass", "bandpass", "notch", "none"] = "lowpass"
    cutoff_hz: float | None = 15000.0
    denoising_enabled: bool = False
    wavelet: Literal["haar", "db2", "db4", "sym4"] = "db4"
    noise_augmentation_enabled: bool = False
    segmentation_mode: Literal["auto_onset", "inception_aligned", "sliding_window"] = "auto_onset"
    window_size_samples: int = Field(default=1024, ge=16)
    normalization_method: Literal["z_score", "min_max", "robust", "none"] = "z_score"
    persist_to_db: bool = True


class PreprocessingRunApiResponse(BaseModel):
    """Summary response containing validation report, statistics, and split artifact paths."""

    validation_report: DatasetValidationReport
    statistics_report: DatasetStatisticsReport
    denoising_evaluation: dict[str, Any] | None = None
    saved_paths: dict[str, Any]


@router.post(
    "/run",
    response_model=PreprocessingRunApiResponse,
    status_code=status.HTTP_200_OK,
    summary="Validate and Preprocess Generated Waveform Dataset",
)
def run_preprocessing_pipeline(
    payload: PreprocessingRunApiRequest,
    settings: AppSettings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
) -> PreprocessingRunApiResponse:
    """Load raw waveforms, validate signals, split, filter/segment/normalize (train-only), and save."""
    npz_path = settings.resolve_path(payload.dataset_npz_path)
    csv_path = settings.resolve_path(payload.manifest_csv_path) if payload.manifest_csv_path else None
    loaded = load_generated_dataset(
        npz_path,
        manifest_csv_path=csv_path,
        dataset_name=payload.dataset_name,
        default_sampling_rate_hz=settings.simulation.sampling_rate_hz,
        default_cable_length_km=settings.cable.length_km,
    )

    pipeline_cfg = PreprocessingPipelineConfig.from_app_settings(
        settings,
        enable_denoising=payload.denoising_enabled,
        enable_noise_augmentation=payload.noise_augmentation_enabled,
    )
    pipeline_cfg.filtering = FilterConfig(
        enabled=payload.filter_enabled,
        filter_type=payload.filter_type,
        cutoff_hz=payload.cutoff_hz,
    )
    pipeline_cfg.denoising = WaveletDenoisingConfig(
        enabled=payload.denoising_enabled,
        wavelet=payload.wavelet,
    )
    pipeline_cfg.segmentation = SegmentationConfig(
        mode=payload.segmentation_mode,
        window_size_samples=payload.window_size_samples,
        stride_samples=settings.dataset.stride_samples,
        nominal_frequency_hz=settings.cable.nominal_frequency_hz,
        fallback_event_sample=int(
            round(settings.simulation.pre_fault_duration_sec * settings.simulation.sampling_rate_hz)
        ),
    )
    pipeline_cfg.normalization = NormalizationConfig(
        method=payload.normalization_method,
        scope="per_channel",
    )

    pipeline = PreprocessingPipeline(pipeline_cfg, settings=settings)
    result = pipeline.run(
        loaded,
        output_dir=Path(settings.resolve_path(settings.dataset.processed_dir)) / loaded.dataset_name,
        db_session=session if payload.persist_to_db else None,
    )
    return PreprocessingRunApiResponse(
        validation_report=result.validation_report,
        statistics_report=result.statistics_report,
        denoising_evaluation=result.denoising_evaluation,
        saved_paths=result.saved_paths,
    )
