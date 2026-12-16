"""Service layer for multi-task fault inference and SQLite audit logging."""

from __future__ import annotations

from datetime import datetime, timezone
import time
from typing import Any, Literal
import uuid

import numpy as np
from sqlalchemy.orm import Session

from src.core.config import AppSettings, get_settings
from src.core.exceptions import DomainValidationError, NotFoundError
from src.db.repositories import (
    CableProfileRepository,
    FaultPredictionRepository,
    ModelArtifactRepository,
)
from src.db.schemas import FaultPredictionCreate, FaultPredictionRead
from src.models.deep_learning import load_model_checkpoint


class PredictionService:
    """Validates six-channel waveforms, runs PyTorch inference, and logs predictions to SQLite."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()

    def _resolve_cable_profile_id(self, session: Session, requested_id: int | None) -> int | None:
        if requested_id is not None:
            return requested_id
        active = CableProfileRepository(session).list_active()
        return int(active[0].id) if active else None

    def _resolve_model_artifact(
        self, session: Session, checkpoint_path: str
    ) -> Any | None:
        artifacts = ModelArtifactRepository(session).list_all()
        target_norm = str(checkpoint_path).replace("\\", "/").lower()
        for art in artifacts:
            if art.artifact_path.replace("\\", "/").lower() == target_norm:
                return art
        return None

    def _resolve_model_artifact_id(
        self, session: Session, checkpoint_path: str
    ) -> int | None:
        art = self._resolve_model_artifact(session, checkpoint_path)
        return int(art.id) if art is not None else None

    def predict(
        self,
        *,
        checkpoint_path: str,
        waveforms: list[list[float]] | np.ndarray,
        sample_id: str | None = None,
        input_layout: Literal["btc", "bct"] = "btc",
        cable_profile_id: int | None = None,
        persist_to_db: bool = True,
        session: Session | None = None,
    ) -> dict[str, Any]:
        """Run inference and return fault class, localized distance, High-R, and cable health status."""
        ckpt_file = self.settings.resolve_path(checkpoint_path)
        if not ckpt_file.exists():
            raise NotFoundError(f"Model checkpoint not found: {ckpt_file}")

        arr = np.asarray(waveforms, dtype=np.float32)
        if arr.ndim != 2:
            raise DomainValidationError(
                f"Expected a 2D single waveform matrix (T, 6) or (6, T), got shape {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise DomainValidationError("Input waveform matrix contains NaN or infinite values.")

        resolved_sample_id = sample_id or f"pred-{uuid.uuid4().hex[:10]}"
        predictor = load_model_checkpoint(ckpt_file, device=self.settings.model.device)

        t0 = time.perf_counter()
        result = predictor.predict_single(
            arr,
            sample_id=resolved_sample_id,
            input_layout=input_layout,
        )
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        logged_id: int | None = None
        request_uuid: str | None = None
        created_at_iso = datetime.now(timezone.utc).isoformat()
        model_name = ckpt_file.parent.parent.name if ckpt_file.parent.name == "checkpoints" else ckpt_file.stem
        model_version = "v1.0.0"

        if persist_to_db and session is not None:
            prof_id = self._resolve_cable_profile_id(session, cable_profile_id)
            if prof_id is not None:
                art = self._resolve_model_artifact(session, str(ckpt_file))
                art_id = int(art.id) if art is not None else None
                if art is not None:
                    model_name = art.name
                    model_version = art.version
                request_uuid = f"req-{uuid.uuid4().hex[:12]}"
                created = FaultPredictionRepository(session).create_from_schema(
                    FaultPredictionCreate(
                        request_uuid=request_uuid,
                        cable_profile_id=prof_id,
                        model_artifact_id=art_id,
                        predicted_fault_type=result["predicted_class"],
                        confidence_score=float(result["confidence_score"]),
                        predicted_distance_km=result["predicted_distance_km"],
                        inference_time_ms=inference_ms,
                        diagnostics_json={
                            "sample_id": resolved_sample_id,
                            "request_uuid": request_uuid,
                            "checkpoint_path": str(ckpt_file),
                            "model_name": model_name,
                            "model_version": model_version,
                            "is_high_r": result["is_high_r"],
                            "high_r_prob": result["high_r_prob"],
                            "is_healthy": result["is_healthy"],
                            "cable_healthy_prob": result["cable_healthy_prob"],
                            "cable_faulted_prob": result["cable_faulted_prob"],
                            "class_probabilities": result["class_probabilities"],
                        },
                    )
                )
                logged_id = int(created.id)
                if created.created_at is not None:
                    created_at_iso = created.created_at.isoformat()

        return {
            **result,
            "checkpoint_path": str(ckpt_file),
            "inference_time_ms": inference_ms,
            "high_r_status": "HIGH_R_DETECTED" if result["is_high_r"] else "NON_HIGH_R",
            "cable_health_status": "HEALTHY" if result["is_healthy"] else "FAULTED",
            "logged_prediction_id": logged_id,
            "request_uuid": request_uuid,
            "model_name": model_name,
            "model_version": model_version,
            "predicted_at_utc": created_at_iso,
        }

    def list_history(self, session: Session, *, limit: int = 50) -> list[dict[str, Any]]:
        """Retrieve recent logged prediction events from SQLite."""
        rows = FaultPredictionRepository(session).list_recent(limit=limit)
        return [FaultPredictionRead.model_validate(r).model_dump(mode="json") for r in rows]
