"""API endpoints for CNN–BiLSTM–SE architecture inspection, multi-task training, and inference."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, status
import numpy as np
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.api.dependencies import get_app_settings, get_db_session
from src.core.config import AppSettings
from src.models.deep_learning import (
    CNNBiLSTMSEModel,
    MultiTaskTrainer,
    MultiTaskTrainingConfig,
    MultiTaskTrainingReport,
    OptunaTuningConfig,
    load_approved_splits,
    load_model_checkpoint,
)

router = APIRouter(prefix="/api/v1/model", tags=["Deep Learning"])


class DeepLearningTrainApiRequest(BaseModel):
    """HTTP payload to train and evaluate CNN–BiLSTM–SE on a Phase 6 release directory."""

    release_dir: str = Field(min_length=1)
    experiment_name: str = Field(default="api_cnn_bilstm_se", min_length=1, max_length=120)
    epochs: int = Field(default=15, ge=1, le=500)
    batch_size: int = Field(default=32, ge=1, le=512)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    early_stopping_patience: int = Field(default=5, ge=1)
    enable_tensorboard: bool = True
    enable_optuna_tuning: bool = False
    optuna_trials: int = Field(default=3, ge=1, le=50)
    persist_to_db: bool = True


class DeepLearningPredictApiRequest(BaseModel):
    """HTTP payload for single-waveform multi-task fault inference from a saved checkpoint."""

    checkpoint_path: str = Field(min_length=1)
    waveforms: list[list[float]] = Field(min_length=8)
    sample_id: str = Field(default="api_sample_001", min_length=1, max_length=120)


@router.get(
    "/architecture",
    status_code=status.HTTP_200_OK,
    summary="Inspect CNN–BiLSTM–SE Architecture and Parameter Counts",
)
def get_model_architecture_summary(
    settings: AppSettings = Depends(get_app_settings),
) -> dict[str, Any]:
    """Instantiate configured CNN–BiLSTM–SE model and return architecture specification & parameter breakdown."""
    model = CNNBiLSTMSEModel.from_app_settings(settings, move_to_device=True)
    return model.architecture_summary()


@router.post(
    "/train",
    response_model=MultiTaskTrainingReport,
    status_code=status.HTTP_200_OK,
    summary="Train and Evaluate Multi-Task CNN–BiLSTM–SE Model",
)
def train_multitask_model(
    payload: DeepLearningTrainApiRequest,
    settings: AppSettings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
) -> MultiTaskTrainingReport:
    """Train on approved splits, save best checkpoint/logs/TensorBoard events, and evaluate val/test."""
    rel_path = settings.resolve_path(payload.release_dir)
    splits = load_approved_splits(rel_path)

    train_cfg = MultiTaskTrainingConfig.from_app_settings(
        settings,
        experiment_name=payload.experiment_name,
        dataset_name=splits["train"].dataset_name,
        dataset_version=splits["train"].dataset_version,
    )
    train_cfg.epochs = payload.epochs
    train_cfg.batch_size = payload.batch_size
    train_cfg.learning_rate = payload.learning_rate
    train_cfg.early_stopping_patience = payload.early_stopping_patience
    train_cfg.enable_tensorboard = payload.enable_tensorboard
    if payload.enable_optuna_tuning:
        train_cfg.optuna_tuning = OptunaTuningConfig(
            n_trials=payload.optuna_trials,
            epochs_per_trial=min(4, payload.epochs),
            early_stopping_patience=min(3, payload.early_stopping_patience),
        )

    trainer = MultiTaskTrainer(settings)
    return trainer.run(
        splits,
        config=train_cfg,
        db_session=session if payload.persist_to_db else None,
    )


@router.post(
    "/predict",
    status_code=status.HTTP_200_OK,
    summary="Run Single-Sample Multi-Task Fault Inference",
)
def predict_single_waveform(
    payload: DeepLearningPredictApiRequest,
    settings: AppSettings = Depends(get_app_settings),
) -> dict[str, Any]:
    """Load trained CNN–BiLSTM–SE checkpoint and run multi-task prediction on a `(T, 6)` waveform."""
    ckpt_path = settings.resolve_path(payload.checkpoint_path)
    predictor = load_model_checkpoint(ckpt_path, device=settings.model.device)
    wf_arr = np.asarray(payload.waveforms, dtype=np.float32)
    return predictor.predict_single(wf_arr, sample_id=payload.sample_id)
