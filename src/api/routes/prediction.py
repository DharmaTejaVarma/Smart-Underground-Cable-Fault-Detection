"""Prediction API endpoints returning fault classification, distance, High-R, and health status."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.api.dependencies import get_app_settings, get_db_session
from src.core.config import AppSettings
from src.services import PredictionService

router = APIRouter(prefix="/api/v1/prediction", tags=["Fault Prediction"])


class WaveformPredictApiRequest(BaseModel):
    """HTTP payload submitting a six-channel waveform `(T, 6)` or `(6, T)` for multi-task prediction."""

    checkpoint_path: str = Field(min_length=1)
    waveforms: list[list[float]] = Field(min_length=6)
    sample_id: str | None = Field(default=None, max_length=120)
    input_layout: Literal["btc", "bct"] = "btc"
    cable_profile_id: int | None = Field(default=None, gt=0)
    persist_to_db: bool = True


@router.post(
    "/predict",
    status_code=status.HTTP_200_OK,
    summary="Submit Waveform for Multi-Task Fault Prediction",
)
def predict_fault(
    payload: WaveformPredictApiRequest,
    settings: AppSettings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
) -> dict[str, Any]:
    """Predict fault class, localized distance (when applicable), High-R status, and cable health."""
    svc = PredictionService(settings)
    return svc.predict(
        checkpoint_path=payload.checkpoint_path,
        waveforms=payload.waveforms,
        sample_id=payload.sample_id,
        input_layout=payload.input_layout,
        cable_profile_id=payload.cable_profile_id,
        persist_to_db=payload.persist_to_db,
        session=session if payload.persist_to_db else None,
    )


@router.get("/history", summary="Retrieve Recent Fault Prediction Audit Logs")
def list_prediction_history(
    limit: int = 50,
    settings: AppSettings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
) -> list[dict[str, Any]]:
    """List recent prediction logs recorded in SQLite."""
    return PredictionService(settings).list_history(session, limit=limit)
