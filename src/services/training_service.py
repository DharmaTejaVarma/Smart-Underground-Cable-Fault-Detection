"""Service layer for async/sync multi-task model training, status, history, and checkpoints."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import uuid

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session, sessionmaker

from src.core.config import AppSettings, get_settings
from src.core.exceptions import ConflictError, NotFoundError
from src.db.repositories import ModelArtifactRepository
from src.db.schemas import ModelArtifactRead
from src.models.deep_learning import (
    EpochMetricsRecord,
    MultiTaskTrainer,
    MultiTaskTrainingConfig,
    OptunaTuningConfig,
    load_approved_splits,
)
from src.services.job_queue import (
    BackgroundJobManager,
    BackgroundJobStatus,
    JobExecutionContext,
)


class TrainingJobState(BaseModel):
    """Persisted live tracking state for a deep learning training job."""

    job_id: str
    experiment_name: str
    release_dir: str
    status: BackgroundJobStatus
    epochs_configured: int
    epochs_completed: int = 0
    progress_pct: float = 0.0
    current_stage: str = "queued"
    best_checkpoint_pt: str | None = None
    latest_metrics: EpochMetricsRecord | None = None
    history: list[EpochMetricsRecord] = Field(default_factory=list)
    saved_paths: dict[str, Any] | None = None
    error: str | None = None
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TrainingService:
    """Orchestrates CNN–BiLSTM–SE training jobs, live history tracking, and checkpoints."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        *,
        job_manager: BackgroundJobManager | None = None,
        session_factory: sessionmaker[Any] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.job_manager = job_manager
        self.session_factory = session_factory
        self._jobs_dir = (
            self.settings.resolve_path(self.settings.model.experiments_dir) / "_training_jobs"
        )
        self._jobs_dir.mkdir(parents=True, exist_ok=True)

    def _state_file(self, job_id: str) -> Path:
        return self._jobs_dir / f"{job_id}.json"

    def _save_state(self, state: TrainingJobState) -> None:
        updated = state.model_copy(update={"updated_at_utc": datetime.now(timezone.utc)})
        with self._state_file(updated.job_id).open("w", encoding="utf-8") as handle:
            json.dump(updated.model_dump(mode="json"), handle, indent=2)

    def _load_state(self, job_id: str) -> TrainingJobState:
        p = self._state_file(job_id)
        if not p.exists():
            raise NotFoundError(f"Training job '{job_id}' not found.", details={"job_id": job_id})
        return TrainingJobState.model_validate(json.loads(p.read_text(encoding="utf-8")))

    def start_training(
        self,
        *,
        release_dir: str,
        experiment_name: str = "cnn_bilstm_se_run",
        epochs: int = 15,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        early_stopping_patience: int = 8,
        lr_scheduler_type: str = "reduce_on_plateau",
        enable_tensorboard: bool = True,
        enable_optuna_tuning: bool = False,
        optuna_trials: int = 3,
        persist_to_db: bool = True,
        run_async: bool = False,
    ) -> dict[str, Any]:
        """Start a multi-task training run asynchronously via job queue or synchronously."""
        resolved_release = self.settings.resolve_path(release_dir)
        splits = load_approved_splits(resolved_release)

        job_id = f"train-{uuid.uuid4().hex[:10]}"
        train_cfg = MultiTaskTrainingConfig.from_app_settings(
            self.settings,
            experiment_name=experiment_name,
            dataset_name=splits["train"].dataset_name,
            dataset_version=splits["train"].dataset_version,
        )
        train_cfg.epochs = epochs
        train_cfg.batch_size = batch_size
        train_cfg.learning_rate = learning_rate
        train_cfg.weight_decay = weight_decay
        train_cfg.early_stopping_patience = early_stopping_patience
        train_cfg.lr_scheduler_type = lr_scheduler_type  # type: ignore[assignment]
        train_cfg.enable_tensorboard = enable_tensorboard
        # Offline datasets/processed stores pre-standardized waveforms alongside channel_scaler.json.
        # Train on waveforms_raw so the checkpoint bundles the true physical Volts/Amperes standardizer.
        if (
            train_cfg.waveform_source == "auto_processed_first"
            and train_cfg.standardize_inputs
            and (resolved_release / "channel_scaler.json").exists()
        ):
            train_cfg.waveform_source = "raw"
        if enable_optuna_tuning:
            train_cfg.optuna_tuning = OptunaTuningConfig(
                n_trials=optuna_trials,
                epochs_per_trial=min(4, epochs),
                early_stopping_patience=min(3, early_stopping_patience),
            )

        initial_state = TrainingJobState(
            job_id=job_id,
            experiment_name=experiment_name,
            release_dir=str(resolved_release),
            status=BackgroundJobStatus.QUEUED,
            epochs_configured=epochs,
            current_stage="queued",
        )
        self._save_state(initial_state)

        def _execute(ctx: JobExecutionContext | None) -> dict[str, Any]:
            state = self._load_state(job_id)
            state.status = BackgroundJobStatus.RUNNING
            state.current_stage = "training"
            self._save_state(state)

            def _on_epoch(rec: EpochMetricsRecord) -> None:
                st = self._load_state(job_id)
                hist = list(st.history)
                hist.append(rec)
                pct = round((rec.epoch / float(max(1, epochs))) * 100.0, 2)
                st.epochs_completed = rec.epoch
                st.progress_pct = pct
                st.latest_metrics = rec
                st.history = hist
                st.current_stage = f"epoch_{rec.epoch}_of_{epochs}"
                self._save_state(st)
                if ctx is not None:
                    ctx.update_progress(
                        progress_pct=pct,
                        current_stage=st.current_stage,
                        metadata_updates={"val_accuracy": rec.val_accuracy, "val_total_loss": rec.val_total_loss},
                    )

            cancel_fn = ctx.is_cancelled if ctx is not None else None
            trainer = MultiTaskTrainer(self.settings)

            try:
                if persist_to_db and self.session_factory is not None:
                    with self.session_factory() as db_sess:
                        report = trainer.run(
                            splits,
                            config=train_cfg,
                            db_session=db_sess,
                            progress_callback=_on_epoch,
                            cancel_check=cancel_fn,
                        )
                        db_sess.commit()
                else:
                    report = trainer.run(
                        splits,
                        config=train_cfg,
                        progress_callback=_on_epoch,
                        cancel_check=cancel_fn,
                    )

                st_done = self._load_state(job_id)
                st_done.status = (
                    BackgroundJobStatus.CANCELLED
                    if report.cancelled
                    else BackgroundJobStatus.COMPLETED
                )
                st_done.progress_pct = round(
                    (report.epochs_completed / float(max(1, epochs))) * 100.0, 2
                ) if report.cancelled else 100.0
                st_done.current_stage = "cancelled" if report.cancelled else "completed"
                st_done.best_checkpoint_pt = report.saved_paths.get("best_checkpoint_pt")
                st_done.saved_paths = report.saved_paths
                st_done.history = report.history
                self._save_state(st_done)

                return {
                    "status": st_done.status.value,
                    "progress_pct": st_done.progress_pct,
                    "current_stage": st_done.current_stage,
                    "metadata_updates": {
                        "best_checkpoint_pt": st_done.best_checkpoint_pt,
                        "experiment_name": experiment_name,
                    },
                    "report": report.model_dump(mode="json"),
                }
            except Exception as exc:
                st_err = self._load_state(job_id)
                st_err.status = BackgroundJobStatus.FAILED
                st_err.current_stage = "failed"
                st_err.error = str(exc)
                self._save_state(st_err)
                raise

        if not run_async or self.job_manager is None:
            outcome = _execute(None)
            return {
                "execution_mode": "sync",
                "job_id": job_id,
                "status": outcome["status"],
                "experiment_name": experiment_name,
                "best_checkpoint_pt": outcome["metadata_updates"]["best_checkpoint_pt"],
                "report": outcome["report"],
            }

        q_info = self.job_manager.submit(
            "training",
            _execute,
            job_id=job_id,
            metadata={"experiment_name": experiment_name, "release_dir": str(resolved_release)},
        )
        return {
            "execution_mode": "async",
            "job_id": q_info.job_id,
            "status": q_info.status.value,
            "experiment_name": experiment_name,
            "queue_info": q_info.model_dump(mode="json"),
        }

    def get_training_status(self, job_id: str) -> dict[str, Any]:
        """Return honest live training progress, status, and saved paths for ``job_id``."""
        state = self._load_state(job_id)
        return state.model_dump(mode="json")

    def list_training_jobs(self) -> list[dict[str, Any]]:
        """List all persisted deep learning training jobs newest-first."""
        items: list[TrainingJobState] = []
        for path in self._jobs_dir.glob("*.json"):
            try:
                items.append(TrainingJobState.model_validate(json.loads(path.read_text(encoding="utf-8"))))
            except Exception:
                continue
        items.sort(key=lambda x: x.created_at_utc, reverse=True)
        return [item.model_dump(mode="json") for item in items]

    def cancel_training(self, job_id: str) -> dict[str, Any]:
        """Request safe cooperative cancellation at the next epoch boundary."""
        if self.job_manager is not None:
            try:
                self.job_manager.request_cancel(job_id)
            except (NotFoundError, ConflictError):
                pass
        state = self._load_state(job_id)
        if state.status in (
            BackgroundJobStatus.COMPLETED,
            BackgroundJobStatus.CANCELLED,
            BackgroundJobStatus.FAILED,
        ):
            raise ConflictError(
                f"Training job '{job_id}' cannot be cancelled from status '{state.status.value}'."
            )
        state.status = BackgroundJobStatus.CANCELLING
        state.current_stage = "cancelling"
        self._save_state(state)
        return state.model_dump(mode="json")

    def get_training_history(self, job_id_or_experiment: str) -> dict[str, Any]:
        """Retrieve epoch-by-epoch loss/metric history from a job ID or saved experiment folder."""
        job_path = self._state_file(job_id_or_experiment)
        if job_path.exists():
            state = self._load_state(job_id_or_experiment)
            return {
                "source": "training_job",
                "job_id": state.job_id,
                "experiment_name": state.experiment_name,
                "status": state.status.value,
                "history": [h.model_dump(mode="json") for h in state.history],
            }

        exp_hist = (
            self.settings.resolve_path(self.settings.model.experiments_dir)
            / job_id_or_experiment
            / "history"
            / "training_history.json"
        )
        if exp_hist.exists():
            return {
                "source": "experiment_history_file",
                "experiment_name": job_id_or_experiment,
                "history": json.loads(exp_hist.read_text(encoding="utf-8")),
            }

        raise NotFoundError(
            f"Training history not found for job or experiment '{job_id_or_experiment}'."
        )

    def list_checkpoints(self, session: Session) -> dict[str, Any]:
        """Return both SQLite ModelArtifact records and discovered PyTorch .pt checkpoints."""
        sqlite_artifacts = [
            ModelArtifactRead.model_validate(item).model_dump(mode="json")
            for item in ModelArtifactRepository(session).list_all()
        ]
        exp_root = self.settings.resolve_path(self.settings.model.experiments_dir)
        disk_checkpoints: list[dict[str, Any]] = []
        if exp_root.exists():
            for pt_file in sorted(exp_root.rglob("*.pt")):
                try:
                    stat = pt_file.stat()
                    disk_checkpoints.append(
                        {
                            "checkpoint_path": str(pt_file),
                            "experiment_name": pt_file.parent.parent.name,
                            "filename": pt_file.name,
                            "size_mb": round(stat.st_size / (1024.0 * 1024.0), 4),
                            "modified_at_utc": datetime.fromtimestamp(
                                stat.st_mtime, tz=timezone.utc
                            ).isoformat(),
                        }
                    )
                except Exception:
                    continue

        return {
            "sqlite_model_artifacts": sqlite_artifacts,
            "pytorch_checkpoint_files": disk_checkpoints,
        }
