"""Training API endpoints for starting training, monitoring progress/history, cancelling, and listing checkpoints."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session, sessionmaker

from src.api.dependencies import (
    get_app_settings,
    get_db_session,
    get_job_manager,
    get_session_factory,
)
from src.core.config import AppSettings
from src.services import BackgroundJobManager, TrainingService

router = APIRouter(prefix="/api/v1/training", tags=["Model Training"])


class TrainingStartApiRequest(BaseModel):
    """HTTP payload to start a CNN–BiLSTM–SE multi-task training run."""

    release_dir: str = Field(min_length=1)
    experiment_name: str = Field(default="cnn_bilstm_se_run", min_length=1, max_length=120)
    epochs: int = Field(default=15, ge=1, le=500)
    batch_size: int = Field(default=32, ge=1, le=512)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    early_stopping_patience: int = Field(default=8, ge=1)
    lr_scheduler_type: Literal["reduce_on_plateau", "cosine", "step", "none"] = "reduce_on_plateau"
    enable_tensorboard: bool = True
    enable_optuna_tuning: bool = False
    optuna_trials: int = Field(default=3, ge=1, le=50)
    persist_to_db: bool = True
    run_async: bool = True


@router.post(
    "/start",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start Multi-Task Model Training",
)
def start_model_training(
    payload: TrainingStartApiRequest,
    settings: AppSettings = Depends(get_app_settings),
    job_manager: BackgroundJobManager = Depends(get_job_manager),
    session_factory: sessionmaker[Session] = Depends(get_session_factory),
) -> dict[str, Any]:
    """Start model training asynchronously via the job queue (or synchronously if run_async=False)."""
    svc = TrainingService(
        settings, job_manager=job_manager, session_factory=session_factory
    )
    return svc.start_training(
        release_dir=payload.release_dir,
        experiment_name=payload.experiment_name,
        epochs=payload.epochs,
        batch_size=payload.batch_size,
        learning_rate=payload.learning_rate,
        weight_decay=payload.weight_decay,
        early_stopping_patience=payload.early_stopping_patience,
        lr_scheduler_type=payload.lr_scheduler_type,
        enable_tensorboard=payload.enable_tensorboard,
        enable_optuna_tuning=payload.enable_optuna_tuning,
        optuna_trials=payload.optuna_trials,
        persist_to_db=payload.persist_to_db,
        run_async=payload.run_async,
    )


@router.get("/jobs", summary="List Model Training Jobs")
def list_training_jobs(
    settings: AppSettings = Depends(get_app_settings),
    job_manager: BackgroundJobManager = Depends(get_job_manager),
) -> list[dict[str, Any]]:
    """List persisted deep learning training jobs."""
    return TrainingService(settings, job_manager=job_manager).list_training_jobs()


@router.get("/jobs/{job_id}", summary="Retrieve Training Status & Live Progress")
def get_training_job_status(
    job_id: str,
    settings: AppSettings = Depends(get_app_settings),
    job_manager: BackgroundJobManager = Depends(get_job_manager),
) -> dict[str, Any]:
    """Retrieve honest live training status, completed epochs, and latest losses."""
    return TrainingService(settings, job_manager=job_manager).get_training_status(job_id)


@router.post("/jobs/{job_id}/cancel", summary="Cancel Active Training Job")
def cancel_training_job(
    job_id: str,
    settings: AppSettings = Depends(get_app_settings),
    job_manager: BackgroundJobManager = Depends(get_job_manager),
) -> dict[str, Any]:
    """Request safe cooperative cancellation at the next epoch boundary."""
    return TrainingService(settings, job_manager=job_manager).cancel_training(job_id)


@router.get("/jobs/{job_id_or_experiment}/history", summary="Retrieve Training Epoch History")
def get_training_history(
    job_id_or_experiment: str,
    settings: AppSettings = Depends(get_app_settings),
    job_manager: BackgroundJobManager = Depends(get_job_manager),
) -> dict[str, Any]:
    """Retrieve per-epoch training & validation loss/metric history."""
    return TrainingService(settings, job_manager=job_manager).get_training_history(
        job_id_or_experiment
    )


@router.get("/checkpoints", summary="Retrieve Saved Model Checkpoints")
def list_model_checkpoints(
    settings: AppSettings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Retrieve SQLite registered model artifacts and saved .pt checkpoint files."""
    return TrainingService(settings).list_checkpoints(session)
