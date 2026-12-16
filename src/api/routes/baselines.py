"""API endpoints for Phase 7 traditional ML baseline training and evaluation."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.api.dependencies import get_app_settings, get_db_session
from src.core.config import AppSettings
from src.models.baseline import (
    BaselineBenchmarkRunner,
    BaselineExperimentConfig,
    BaselineExperimentReport,
    FeatureExtractionConfig,
)

router = APIRouter(prefix="/api/v1/baselines", tags=["ML Baselines"])


class BaselineRunApiRequest(BaseModel):
    """HTTP payload to train and evaluate RF, SVM, and RF Regressor on a shared release split."""

    release_dir: str = Field(min_length=1)
    experiment_name: str = Field(default="api_baseline_benchmark", min_length=1, max_length=120)
    rf_n_estimators: int = Field(default=100, ge=10, le=1000)
    svm_c: float = Field(default=10.0, gt=0.0)
    random_state: int = Field(default=42, ge=0)
    persist_to_db: bool = True


@router.post(
    "/run",
    response_model=BaselineExperimentReport,
    status_code=status.HTTP_200_OK,
    summary="Train and Evaluate Traditional ML Baselines on Shared Split",
)
def run_baseline_benchmark(
    payload: BaselineRunApiRequest,
    settings: AppSettings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
) -> BaselineExperimentReport:
    """Train RF classifier, SVM classifier, and RF distance regressor and save to experiments/results/."""
    release_path = settings.resolve_path(payload.release_dir)
    runner = BaselineBenchmarkRunner(settings)
    splits = runner.load_splits_from_release(release_path)

    cfg = BaselineExperimentConfig(
        experiment_name=payload.experiment_name,
        dataset_name=splits["train"].dataset_name,
        dataset_version=splits["train"].dataset_version,
        feature_config=FeatureExtractionConfig(
            sampling_rate_hz=splits["train"].sampling_rate_hz,
            nominal_frequency_hz=settings.cable.nominal_frequency_hz,
        ),
    )
    cfg.rf_classifier.n_estimators = payload.rf_n_estimators
    cfg.rf_classifier.random_state = payload.random_state
    cfg.svm_classifier.c = payload.svm_c
    cfg.svm_classifier.random_state = payload.random_state
    cfg.rf_regressor.n_estimators = payload.rf_n_estimators
    cfg.rf_regressor.random_state = payload.random_state

    return runner.run(
        splits,
        config=cfg,
        db_session=session if payload.persist_to_db else None,
    )
