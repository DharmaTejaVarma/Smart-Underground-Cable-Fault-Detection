"""Multi-task training pipeline, DataLoader dataset, scheduling, TensorBoard, and Optuna tuning."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
import torch
from torch.utils.data import DataLoader, Dataset

from src.core.config import AppSettings, get_settings
from src.core.exceptions import ConfigurationError, DomainValidationError
from src.core.logging import get_logger
from src.dataset.loader import DatasetLoader, ManagedDatasetBundle
from src.db.repositories import ModelArtifactRepository
from src.db.schemas import ModelArtifactCreate
from src.models.deep_learning._tensor_utils import resolve_torch_device
from src.models.deep_learning.evaluate import (
    MultiTaskEvaluationReport,
    evaluate_multitask_model,
)
from src.models.deep_learning.losses import (
    LossEpochTracker,
    MultiTaskCableFaultLoss,
    MultiTaskLossConfig,
    derive_multitask_targets,
)
from src.models.deep_learning.multi_task_model import (
    CNNBiLSTMSEModel,
    MultiTaskModelConfig,
)
from src.models.deep_learning.predict import (
    ChannelStandardizer,
    WaveformSource,
    load_model_checkpoint,
    save_model_checkpoint,
    select_bundle_waveforms,
)

logger = get_logger("models.deep_learning.train")

MonitorMetric = Literal["val_total_loss", "val_accuracy", "val_macro_f1"]
SchedulerType = Literal["reduce_on_plateau", "cosine", "step", "none"]


def _seed_everything(seed: int) -> None:
    """Set deterministic Python, NumPy, and PyTorch seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_split_signature(splits: dict[str, ManagedDatasetBundle]) -> str:
    """Generate SHA-256 signature over sample IDs in provided splits for fair comparison tracking."""
    payload = {name: splits[name].sample_ids for name in sorted(splits.keys())}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def resolve_split_dir(release_dir: Path, split_name: str) -> Path:
    """Resolve split directory for either Phase 6 (`splits/val`) or `datasets/processed/` (`validation`)."""
    legacy_dir = release_dir / "splits" / split_name
    if legacy_dir.exists():
        return legacy_dir
    alt_name = {"train": "train", "val": "validation", "test": "test"}.get(split_name, split_name)
    alt_dir = release_dir / alt_name
    if alt_dir.exists():
        return alt_dir
    return legacy_dir


def load_approved_splits(release_dir: str | Path) -> dict[str, ManagedDatasetBundle]:
    """Load approved train, validation, and test splits from a Phase 6 release or offline dataset directory."""
    rel_path = Path(release_dir)
    if not rel_path.exists():
        raise DomainValidationError(f"Release directory not found: {rel_path}")

    loader = DatasetLoader()
    splits: dict[str, ManagedDatasetBundle] = {}
    for split_name in ("train", "val", "test"):
        sp_dir = resolve_split_dir(rel_path, split_name)
        if not sp_dir.exists():
            raise DomainValidationError(
                f"Missing split directory '{split_name}' in release {rel_path}."
            )
        splits[split_name] = loader.load_raw(sp_dir, dataset_name=f"{rel_path.name}_{split_name}")

    _validate_disjoint_splits(splits, require_test=True)
    return splits


def _validate_disjoint_splits(
    splits: dict[str, ManagedDatasetBundle],
    *,
    require_test: bool = True,
) -> None:
    """Verify required splits exist, are non-empty, and share zero overlapping sample IDs."""
    required = ("train", "val", "test") if require_test else ("train", "val")
    for split_name in required:
        if split_name not in splits or len(splits[split_name].sample_ids) == 0:
            raise DomainValidationError(
                f"Split dictionary must contain non-empty '{split_name}' bundle."
            )

    seen_ids: dict[str, str] = {}
    for split_name, bundle in splits.items():
        for sid in bundle.sample_ids:
            if sid in seen_ids:
                raise DomainValidationError(
                    f"Data leakage detected: sample_id '{sid}' appears in both "
                    f"'{seen_ids[sid]}' and '{split_name}' splits."
                )
            seen_ids[sid] = split_name


class CableFaultWaveformDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset returning six-channel waveforms, class indices, and fault distances."""

    def __init__(
        self,
        waveforms: np.ndarray,
        y_class: np.ndarray,
        y_distance_km: np.ndarray,
        *,
        sample_ids: list[str] | None = None,
    ) -> None:
        wf = np.asarray(waveforms, dtype=np.float32)
        cls_arr = np.asarray(y_class, dtype=np.int64)
        dist_arr = np.asarray(y_distance_km, dtype=np.float32)

        if wf.ndim != 3 or wf.shape[0] <= 0:
            raise DomainValidationError(
                f"CableFaultWaveformDataset expected 3D waveform tensor, got shape {wf.shape}."
            )
        if len(cls_arr) != wf.shape[0] or len(dist_arr) != wf.shape[0]:
            raise DomainValidationError(
                "Waveform count does not match y_class or y_distance_km lengths."
            )
        if not np.all(np.isfinite(wf)):
            raise DomainValidationError("Waveforms contain NaN or infinite values.")

        self.waveforms = torch.from_numpy(np.ascontiguousarray(wf))
        self.fault_class = torch.from_numpy(np.ascontiguousarray(cls_arr))
        self.distance_km = torch.from_numpy(np.ascontiguousarray(dist_arr))
        self.sample_ids = sample_ids or [f"sample_{i:05d}" for i in range(wf.shape[0])]

    @classmethod
    def from_bundle(
        cls,
        bundle: ManagedDatasetBundle,
        *,
        waveform_source: WaveformSource = "auto_processed_first",
        standardizer: ChannelStandardizer | None = None,
    ) -> "CableFaultWaveformDataset":
        """Construct PyTorch Dataset from a Phase 6 ``ManagedDatasetBundle``."""
        raw_or_proc, _ = select_bundle_waveforms(bundle, waveform_source=waveform_source)
        arr = standardizer.transform(raw_or_proc) if standardizer is not None else raw_or_proc
        return cls(
            arr,
            bundle.y_class,
            bundle.y_distance_km,
            sample_ids=list(bundle.sample_ids),
        )

    def __len__(self) -> int:
        return int(self.waveforms.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.waveforms[idx], self.fault_class[idx], self.distance_km[idx]


def build_split_dataloaders(
    splits: dict[str, ManagedDatasetBundle],
    *,
    batch_size: int = 64,
    waveform_source: WaveformSource = "auto_processed_first",
    standardize_inputs: bool = True,
    symmetric_channel_scaling: bool = False,
    num_workers: int = 0,
    seed: int = 42,
    include_test: bool = False,
) -> tuple[dict[str, DataLoader[Any]], ChannelStandardizer | None, str]:
    """Fit optional standardizer strictly on train split and construct PyTorch DataLoaders."""
    _validate_disjoint_splits(splits, require_test=include_test)

    train_arr, resolved_source = select_bundle_waveforms(
        splits["train"], waveform_source=waveform_source
    )
    sym_groups = ((0, 1, 2), (3, 4, 5)) if (symmetric_channel_scaling and train_arr.shape[2] == 6) else None
    standardizer = (
        ChannelStandardizer.fit(train_arr, symmetric_groups=sym_groups)
        if standardize_inputs
        else None
    )

    loaders: dict[str, DataLoader[Any]] = {}
    generator = torch.Generator().manual_seed(seed)
    split_keys = ("train", "val", "test") if (include_test and "test" in splits) else ("train", "val")

    for split_name in split_keys:
        ds = CableFaultWaveformDataset.from_bundle(
            splits[split_name],
            waveform_source=waveform_source,
            standardizer=standardizer,
        )
        loaders[split_name] = DataLoader(
            ds,
            batch_size=min(max(1, batch_size), len(ds)) if split_name != "train" else max(1, batch_size),
            shuffle=(split_name == "train"),
            num_workers=num_workers,
            generator=generator if split_name == "train" else None,
            drop_last=False,
        )

    return loaders, standardizer, resolved_source


class EarlyStoppingMonitor:
    """Stateful validation monitor triggering checkpointing and early stopping."""

    def __init__(
        self,
        *,
        patience: int = 8,
        min_delta: float = 1e-4,
        mode: Literal["min", "max"] = "min",
    ) -> None:
        self.patience = max(1, patience)
        self.min_delta = min_delta
        self.mode = mode
        self.best_score: float | None = None
        self.best_epoch: int = 0
        self.epochs_without_improvement: int = 0

    def is_improvement(self, score: float) -> bool:
        """Return True if ``score`` strictly improves past best by at least ``min_delta``."""
        if self.best_score is None:
            return True
        if self.mode == "min":
            return score < (self.best_score - self.min_delta)
        return score > (self.best_score + self.min_delta)

    def step(self, score: float, epoch: int) -> tuple[bool, bool]:
        """Update monitor for ``epoch`` and return ``(improved, should_stop)``."""
        if self.is_improvement(score):
            self.best_score = float(score)
            self.best_epoch = int(epoch)
            self.epochs_without_improvement = 0
            return True, False

        self.epochs_without_improvement += 1
        should_stop = self.epochs_without_improvement >= self.patience
        return False, should_stop


class OptunaTuningConfig(BaseModel):
    """Hyperparameter search specification executed strictly on train + validation splits."""

    n_trials: int = Field(default=6, ge=1, le=200)
    epochs_per_trial: int = Field(default=8, ge=1, le=100)
    early_stopping_patience: int = Field(default=4, ge=1)
    objective_metric: Literal["val_total_loss", "val_macro_f1"] = "val_total_loss"
    study_name: str = Field(default="cnn_bilstm_se_tuning", min_length=1, max_length=120)
    seed: int = Field(default=42, ge=0)
    tune_architecture: bool = True


class OptunaTuningResult(BaseModel):
    """Summary of Optuna optimization strictly excluding test split data."""

    study_name: str
    objective_metric: str
    direction: Literal["minimize", "maximize"]
    n_trials_completed: int
    best_trial_number: int
    best_val_objective: float
    best_params: dict[str, Any]
    trials: list[dict[str, Any]]
    test_evaluated_during_tuning: bool = False
    tuning_guardrail_note: str = (
        "Optuna trials trained exclusively on train split and evaluated exclusively on "
        "validation split. Test split was untouched and never reported during tuning."
    )


class MultiTaskTrainingConfig(BaseModel):
    """End-to-end training, scheduler, checkpointing, TensorBoard, and tuning configuration."""

    experiment_name: str = Field(default="cnn_bilstm_se_run", min_length=1, max_length=120)
    dataset_name: str = "cable_fault_dataset"
    dataset_version: str = "v1.0.0"
    waveform_source: WaveformSource = "auto_processed_first"
    standardize_inputs: bool = True
    symmetric_channel_scaling: bool = False
    epochs: int = Field(default=50, ge=1)
    batch_size: int = Field(default=64, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    max_grad_norm: float | None = Field(default=1.0, gt=0.0)
    early_stopping_patience: int = Field(default=8, ge=1)
    early_stopping_min_delta: float = Field(default=1e-4, ge=0.0)
    monitor_metric: MonitorMetric = "val_total_loss"
    lr_scheduler_type: SchedulerType = "reduce_on_plateau"
    lr_scheduler_patience: int = Field(default=3, ge=1)
    lr_scheduler_factor: float = Field(default=0.5, gt=0.0, lt=1.0)
    min_lr: float = Field(default=1e-6, gt=0.0)
    enable_tensorboard: bool = True
    num_workers: int = Field(default=0, ge=0)
    random_seed: int = Field(default=42, ge=0)
    evaluate_test_after_training: bool = True
    model_config_override: MultiTaskModelConfig | None = None
    loss_config: MultiTaskLossConfig = Field(default_factory=MultiTaskLossConfig)
    optuna_tuning: OptunaTuningConfig | None = None

    @classmethod
    def from_app_settings(
        cls,
        settings: AppSettings,
        *,
        experiment_name: str = "cnn_bilstm_se_run",
        dataset_name: str = "cable_fault_dataset",
        dataset_version: str = "v1.0.0",
    ) -> "MultiTaskTrainingConfig":
        """Build training configuration synchronized with YAML/Pydantic ``settings.model``."""
        m = settings.model
        model_cfg = MultiTaskModelConfig.from_app_settings(settings)
        loss_cfg = MultiTaskLossConfig(
            classification_weight=m.classification_loss_weight,
            localization_weight=m.localization_loss_weight,
            high_r_weight=m.high_r_loss_weight,
            health_weight=m.health_loss_weight,
            distance_loss_type=m.distance_loss_type,
            num_fault_classes=m.num_fault_classes,
        )
        return cls(
            experiment_name=experiment_name,
            dataset_name=dataset_name,
            dataset_version=dataset_version,
            epochs=m.epochs,
            batch_size=m.batch_size,
            learning_rate=m.learning_rate,
            weight_decay=m.weight_decay,
            early_stopping_patience=m.early_stopping_patience,
            random_seed=settings.simulation.random_seed,
            model_config_override=model_cfg,
            loss_config=loss_cfg,
        )


class EpochMetricsRecord(BaseModel):
    """Structured per-epoch training and validation metrics."""

    epoch: int
    learning_rate: float
    train_total_loss: float
    train_fault_class_loss: float
    train_distance_loss: float
    train_high_r_loss: float
    train_cable_health_loss: float
    val_total_loss: float
    val_fault_class_loss: float
    val_distance_loss: float
    val_high_r_loss: float
    val_cable_health_loss: float
    val_accuracy: float
    val_macro_f1: float
    val_distance_mae_km: float | None
    val_high_r_f1: float
    val_cable_health_f1: float
    is_best_epoch: bool


class MultiTaskTrainingReport(BaseModel):
    """Final persisted artifact and evaluation report for a completed training experiment."""

    experiment_name: str
    dataset_name: str
    dataset_version: str
    waveform_source: str
    device_used: str
    split_sizes: dict[str, int]
    split_signature_sha256: str
    epochs_configured: int
    epochs_completed: int
    best_epoch: int
    stopped_early: bool
    cancelled: bool = False
    monitor_metric: str
    best_monitored_score: float
    model_parameters: dict[str, Any]
    optuna_tuning: OptunaTuningResult | None = None
    validation_evaluation: MultiTaskEvaluationReport
    test_evaluation: MultiTaskEvaluationReport | None = None
    history: list[EpochMetricsRecord]
    saved_paths: dict[str, Any]
    registered_in_sqlite: bool = False
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


def _create_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: MultiTaskTrainingConfig,
    monitor_mode: Literal["min", "max"],
) -> Any:
    """Create configured PyTorch learning-rate scheduler."""
    if cfg.lr_scheduler_type == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=monitor_mode,
            factor=cfg.lr_scheduler_factor,
            patience=cfg.lr_scheduler_patience,
            min_lr=cfg.min_lr,
        )
    if cfg.lr_scheduler_type == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, cfg.epochs),
            eta_min=cfg.min_lr,
        )
    if cfg.lr_scheduler_type == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=max(1, cfg.epochs // 3),
            gamma=cfg.lr_scheduler_factor,
        )
    return None


def _select_monitor_score(
    metric: MonitorMetric,
    val_losses: dict[str, float],
    val_report: MultiTaskEvaluationReport,
) -> float:
    if metric == "val_total_loss":
        return float(val_losses["total_loss"])
    if metric == "val_accuracy":
        return float(val_report.classification.accuracy)
    return float(val_report.classification.macro_f1)


class _TensorBoardWriterHandle:
    """Context-managed wrapper around ``torch.utils.tensorboard.SummaryWriter``."""

    def __init__(self, log_dir: Path | None, enabled: bool) -> None:
        self.writer = None
        if enabled and log_dir is not None:
            from torch.utils.tensorboard import SummaryWriter

            log_dir.mkdir(parents=True, exist_ok=True)
            self.writer = SummaryWriter(log_dir=str(log_dir))

    def log_epoch(self, record: EpochMetricsRecord) -> None:
        """Write per-task losses, validation scores, and LR scalars to TensorBoard."""
        if self.writer is None:
            return
        ep = record.epoch
        self.writer.add_scalar("loss/train_total", record.train_total_loss, ep)
        self.writer.add_scalar("loss/train_fault_class", record.train_fault_class_loss, ep)
        self.writer.add_scalar("loss/train_distance_masked", record.train_distance_loss, ep)
        self.writer.add_scalar("loss/train_high_r", record.train_high_r_loss, ep)
        self.writer.add_scalar("loss/train_cable_health", record.train_cable_health_loss, ep)

        self.writer.add_scalar("loss/val_total", record.val_total_loss, ep)
        self.writer.add_scalar("loss/val_fault_class", record.val_fault_class_loss, ep)
        self.writer.add_scalar("loss/val_distance_masked", record.val_distance_loss, ep)
        self.writer.add_scalar("loss/val_high_r", record.val_high_r_loss, ep)
        self.writer.add_scalar("loss/val_cable_health", record.val_cable_health_loss, ep)

        self.writer.add_scalar("val/accuracy", record.val_accuracy, ep)
        self.writer.add_scalar("val/macro_f1", record.val_macro_f1, ep)
        if record.val_distance_mae_km is not None:
            self.writer.add_scalar("val/distance_mae_km", record.val_distance_mae_km, ep)
        self.writer.add_scalar("val/high_r_f1", record.val_high_r_f1, ep)
        self.writer.add_scalar("val/cable_health_f1", record.val_cable_health_f1, ep)
        self.writer.add_scalar("train/learning_rate", record.learning_rate, ep)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
            self.writer = None


class OptunaHyperparameterTuner:
    """Optional Optuna hyperparameter tuner operating strictly on train and validation splits."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()

    def tune(
        self,
        train_bundle: ManagedDatasetBundle,
        val_bundle: ManagedDatasetBundle,
        *,
        base_training_config: MultiTaskTrainingConfig,
        tuning_config: OptunaTuningConfig,
        output_dir: Path | None = None,
    ) -> tuple[OptunaTuningResult, MultiTaskTrainingConfig]:
        """Run Optuna trials strictly on train + val splits; test split is never touched."""
        try:
            import optuna
        except ImportError as exc:
            raise ConfigurationError(
                "Optuna is not installed in the current environment. Install `optuna` to enable tuning.",
                details={"error": str(exc)},
            ) from exc

        _validate_disjoint_splits({"train": train_bundle, "val": val_bundle}, require_test=False)

        direction: Literal["minimize", "maximize"] = (
            "minimize" if tuning_config.objective_metric == "val_total_loss" else "maximize"
        )
        sampler = optuna.samplers.TPESampler(seed=tuning_config.seed)
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(
            study_name=tuning_config.study_name,
            direction=direction,
            sampler=sampler,
        )

        base_model_cfg = (
            base_training_config.model_config_override.model_copy(deep=True)
            if base_training_config.model_config_override is not None
            else MultiTaskModelConfig.from_app_settings(self.settings)
        )
        trainer = MultiTaskTrainer(self.settings)
        trial_records: list[dict[str, Any]] = []

        def objective(trial: "optuna.Trial") -> float:
            lr = trial.suggest_float("learning_rate", 3e-4, 5e-3, log=True)
            weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)
            dropout = trial.suggest_float("dropout_rate", 0.05, 0.35)
            loc_w = trial.suggest_float("localization_loss_weight", 0.5, 2.0)
            hr_w = trial.suggest_float("high_r_loss_weight", 0.25, 1.0)
            health_w = trial.suggest_float("health_loss_weight", 0.25, 1.0)

            cand_model_cfg = base_model_cfg.model_copy(deep=True)
            cand_model_cfg.dropout_rate = dropout
            if tuning_config.tune_architecture:
                cand_model_cfg.bilstm_hidden_dim = trial.suggest_categorical(
                    "bilstm_hidden_dim", [32, 64]
                )
                cand_model_cfg.fusion_dim = trial.suggest_categorical("fusion_dim", [64, 128])
                cand_model_cfg.se_reduction_ratio = trial.suggest_categorical(
                    "se_reduction_ratio", [4, 8]
                )

            cand_loss_cfg = base_training_config.loss_config.model_copy(
                update={
                    "localization_weight": loc_w,
                    "high_r_weight": hr_w,
                    "health_weight": health_w,
                }
            )
            cand_model_cfg.classification_loss_weight = cand_loss_cfg.classification_weight
            cand_model_cfg.localization_loss_weight = cand_loss_cfg.localization_weight
            cand_model_cfg.high_r_loss_weight = cand_loss_cfg.high_r_weight
            cand_model_cfg.health_loss_weight = cand_loss_cfg.health_weight

            trial_train_cfg = base_training_config.model_copy(
                update={
                    "experiment_name": f"{base_training_config.experiment_name}_trial_{trial.number}",
                    "epochs": tuning_config.epochs_per_trial,
                    "early_stopping_patience": tuning_config.early_stopping_patience,
                    "learning_rate": lr,
                    "weight_decay": weight_decay,
                    "monitor_metric": tuning_config.objective_metric,
                    "enable_tensorboard": False,
                    "evaluate_test_after_training": False,
                    "optuna_tuning": None,
                    "model_config_override": cand_model_cfg,
                    "loss_config": cand_loss_cfg,
                    "random_seed": tuning_config.seed + trial.number,
                }
            )

            _, val_eval, best_score, best_ep = trainer._train_core(
                train_bundle=train_bundle,
                val_bundle=val_bundle,
                config=trial_train_cfg,
                checkpoint_path=None,
                tensorboard_dir=None,
            )
            trial_records.append(
                {
                    "trial_number": trial.number,
                    "params": trial.params,
                    "best_epoch": best_ep,
                    "val_objective": round(float(best_score), 6),
                    "val_accuracy": val_eval.classification.accuracy,
                    "val_macro_f1": val_eval.classification.macro_f1,
                    "val_distance_mae_km": val_eval.localization_oracle_masked.mae_km,
                    "val_high_r_f1": val_eval.high_r_detection.f1_score,
                    "val_cable_health_f1": val_eval.cable_health_classification.f1_score,
                }
            )
            return float(best_score)

        study.optimize(objective, n_trials=tuning_config.n_trials)

        best_p = dict(study.best_trial.params)
        tuned_model_cfg = base_model_cfg.model_copy(deep=True)
        tuned_model_cfg.dropout_rate = float(best_p["dropout_rate"])
        if tuning_config.tune_architecture:
            tuned_model_cfg.bilstm_hidden_dim = int(best_p["bilstm_hidden_dim"])
            tuned_model_cfg.fusion_dim = int(best_p["fusion_dim"])
            tuned_model_cfg.se_reduction_ratio = int(best_p["se_reduction_ratio"])

        tuned_loss_cfg = base_training_config.loss_config.model_copy(
            update={
                "localization_weight": float(best_p["localization_loss_weight"]),
                "high_r_weight": float(best_p["high_r_loss_weight"]),
                "health_weight": float(best_p["health_loss_weight"]),
            }
        )
        tuned_model_cfg.localization_loss_weight = tuned_loss_cfg.localization_weight
        tuned_model_cfg.high_r_loss_weight = tuned_loss_cfg.high_r_weight
        tuned_model_cfg.health_loss_weight = tuned_loss_cfg.health_weight

        updated_train_cfg = base_training_config.model_copy(
            update={
                "learning_rate": float(best_p["learning_rate"]),
                "weight_decay": float(best_p["weight_decay"]),
                "model_config_override": tuned_model_cfg,
                "loss_config": tuned_loss_cfg,
                "optuna_tuning": None,
            }
        )

        result = OptunaTuningResult(
            study_name=tuning_config.study_name,
            objective_metric=tuning_config.objective_metric,
            direction=direction,
            n_trials_completed=len(study.trials),
            best_trial_number=int(study.best_trial.number),
            best_val_objective=round(float(study.best_trial.value), 6),
            best_params=best_p,
            trials=trial_records,
            test_evaluated_during_tuning=False,
        )

        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            with (output_dir / "optuna_study.json").open("w", encoding="utf-8") as handle:
                json.dump(result.model_dump(mode="json"), handle, indent=2)
            pd.DataFrame(trial_records).to_csv(output_dir / "optuna_trials.csv", index=False)

        logger.info(
            "Optuna tuning finished (%d trials, test untouched). Best trial=%d (%s=%.4f).",
            result.n_trials_completed,
            result.best_trial_number,
            tuning_config.objective_metric,
            result.best_val_objective,
        )
        return result, updated_train_cfg


class MultiTaskTrainer:
    """Trains, checkpoints, tunes, logs, and evaluates the CNN–BiLSTM–SE multi-task network."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()

    def _run_train_epoch(
        self,
        model: CNNBiLSTMSEModel,
        loader: DataLoader[Any],
        loss_fn: MultiTaskCableFaultLoss,
        optimizer: torch.optim.Optimizer,
        max_grad_norm: float | None,
    ) -> dict[str, float]:
        model.train()
        tracker = LossEpochTracker()
        device = model.device

        for wf_batch, cls_batch, dist_batch in loader:
            wf_batch = wf_batch.to(device=device, dtype=torch.float32)
            cls_batch = cls_batch.to(device=device, dtype=torch.long)
            dist_batch = dist_batch.to(device=device, dtype=torch.float32)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(wf_batch, input_layout="btc")
            targets = derive_multitask_targets(
                cls_batch,
                dist_batch,
                num_fault_classes=model.config.num_fault_classes,
            )
            loss_out = loss_fn(outputs, targets)
            loss_out.total_loss.backward()

            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            optimizer.step()
            tracker.update(loss_out, batch_size=int(wf_batch.shape[0]))

        return tracker.compute()

    def _train_core(
        self,
        *,
        train_bundle: ManagedDatasetBundle,
        val_bundle: ManagedDatasetBundle,
        config: MultiTaskTrainingConfig,
        checkpoint_path: Path | None,
        tensorboard_dir: Path | None,
        split_signature: str = "",
        progress_callback: Callable[[EpochMetricsRecord], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[
        dict[str, Any],
        MultiTaskEvaluationReport,
        float,
        int,
    ]:
        """Core train + validation loop completely isolated from test data."""
        _seed_everything(config.random_seed)

        model_cfg = (
            config.model_config_override.model_copy(deep=True)
            if config.model_config_override is not None
            else MultiTaskModelConfig.from_app_settings(self.settings)
        )
        loss_cfg = config.loss_config.model_copy(
            update={"num_fault_classes": model_cfg.num_fault_classes}
        )
        if not model_cfg.use_auxiliary_heads:
            loss_cfg.high_r_weight = 0.0
            loss_cfg.health_weight = 0.0
        model_cfg.classification_loss_weight = loss_cfg.classification_weight
        model_cfg.localization_loss_weight = loss_cfg.localization_weight
        model_cfg.high_r_loss_weight = loss_cfg.high_r_weight
        model_cfg.health_loss_weight = loss_cfg.health_weight
        model_cfg.distance_loss_type = loss_cfg.distance_loss_type

        target_device = resolve_torch_device(model_cfg.device)
        model = CNNBiLSTMSEModel(model_cfg).to(target_device)
        loss_fn = MultiTaskCableFaultLoss(config=loss_cfg).to(target_device)

        loaders, standardizer, resolved_source = build_split_dataloaders(
            {"train": train_bundle, "val": val_bundle},
            batch_size=config.batch_size,
            waveform_source=config.waveform_source,
            standardize_inputs=config.standardize_inputs,
            symmetric_channel_scaling=config.symmetric_channel_scaling,
            num_workers=config.num_workers,
            seed=config.random_seed,
            include_test=False,
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        monitor_mode: Literal["min", "max"] = (
            "min" if config.monitor_metric == "val_total_loss" else "max"
        )
        scheduler = _create_lr_scheduler(optimizer, config, monitor_mode)
        early_stopper = EarlyStoppingMonitor(
            patience=config.early_stopping_patience,
            min_delta=config.early_stopping_min_delta,
            mode=monitor_mode,
        )

        tb_handle = _TensorBoardWriterHandle(tensorboard_dir, config.enable_tensorboard)
        history: list[EpochMetricsRecord] = []
        best_state_dict: dict[str, torch.Tensor] | None = None
        best_val_eval: MultiTaskEvaluationReport | None = None
        stopped_early = False
        cancelled = False

        try:
            for epoch in range(1, config.epochs + 1):
                if epoch > 1 and cancel_check is not None and cancel_check():
                    cancelled = True
                    logger.info("Training cancellation requested before epoch %d.", epoch)
                    break
                train_losses = self._run_train_epoch(
                    model=model,
                    loader=loaders["train"],
                    loss_fn=loss_fn,
                    optimizer=optimizer,
                    max_grad_norm=config.max_grad_norm,
                )
                val_eval, _ = evaluate_multitask_model(
                    model,
                    val_bundle,
                    standardizer=standardizer,
                    loss_fn=loss_fn,
                    waveform_source=config.waveform_source,
                    batch_size=config.batch_size,
                    split_name="val",
                    model_name=config.experiment_name,
                )
                assert val_eval.loss_metrics is not None
                val_losses = val_eval.loss_metrics
                score = _select_monitor_score(config.monitor_metric, val_losses, val_eval)
                current_lr = float(optimizer.param_groups[0]["lr"])

                is_best, should_stop = early_stopper.step(score, epoch)
                if is_best:
                    best_state_dict = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
                    best_val_eval = val_eval
                    if checkpoint_path is not None:
                        save_model_checkpoint(
                            checkpoint_path,
                            model=model,
                            loss_config=loss_cfg,
                            standardizer=standardizer,
                            best_epoch=epoch,
                            best_val_metrics=val_eval.model_dump(mode="json"),
                            dataset_name=config.dataset_name,
                            dataset_version=config.dataset_version,
                            split_signature_sha256=split_signature,
                            waveform_source=resolved_source,
                        )

                record = EpochMetricsRecord(
                    epoch=epoch,
                    learning_rate=round(current_lr, 8),
                    train_total_loss=train_losses["total_loss"],
                    train_fault_class_loss=train_losses["fault_class_loss"],
                    train_distance_loss=train_losses["distance_loss"],
                    train_high_r_loss=train_losses["high_r_loss"],
                    train_cable_health_loss=train_losses["cable_health_loss"],
                    val_total_loss=val_losses["total_loss"],
                    val_fault_class_loss=val_losses["fault_class_loss"],
                    val_distance_loss=val_losses["distance_loss"],
                    val_high_r_loss=val_losses["high_r_loss"],
                    val_cable_health_loss=val_losses["cable_health_loss"],
                    val_accuracy=val_eval.classification.accuracy,
                    val_macro_f1=val_eval.classification.macro_f1,
                    val_distance_mae_km=val_eval.localization_oracle_masked.mae_km,
                    val_high_r_f1=val_eval.high_r_detection.f1_score,
                    val_cable_health_f1=val_eval.cable_health_classification.f1_score,
                    is_best_epoch=is_best,
                )
                history.append(record)
                tb_handle.log_epoch(record)
                if progress_callback is not None:
                    progress_callback(record)

                logger.info(
                    "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | val_acc=%.4f | "
                    "val_mae=%.3f km | lr=%.2e%s",
                    epoch,
                    config.epochs,
                    record.train_total_loss,
                    record.val_total_loss,
                    record.val_accuracy,
                    record.val_distance_mae_km or 0.0,
                    current_lr,
                    " [BEST]" if is_best else "",
                )

                if scheduler is not None:
                    if config.lr_scheduler_type == "reduce_on_plateau":
                        scheduler.step(score)
                    else:
                        scheduler.step()

                if cancel_check is not None and cancel_check():
                    cancelled = True
                    logger.info("Training cancelled safely after completing epoch %d.", epoch)
                    break

                if should_stop:
                    stopped_early = True
                    logger.info(
                        "Early stopping triggered at epoch %d (best epoch %d, %s=%.4f).",
                        epoch,
                        early_stopper.best_epoch,
                        config.monitor_metric,
                        early_stopper.best_score,
                    )
                    break
        finally:
            tb_handle.close()

        final_ckpt_path: Path | None = None
        if checkpoint_path is not None:
            final_ckpt_path = checkpoint_path.parent / "final_model.pt"
            final_epoch = history[-1].epoch if history else 0
            final_val_metrics = (
                val_eval.model_dump(mode="json")
                if history
                else {}
            )
            save_model_checkpoint(
                final_ckpt_path,
                model=model,
                loss_config=loss_cfg,
                standardizer=standardizer,
                best_epoch=final_epoch,
                best_val_metrics=final_val_metrics,
                dataset_name=config.dataset_name,
                dataset_version=config.dataset_version,
                split_signature_sha256=split_signature,
                waveform_source=resolved_source,
            )

        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)
            model.to(target_device)

        assert best_val_eval is not None and early_stopper.best_score is not None
        artifacts = {
            "model": model,
            "model_config": model_cfg,
            "loss_fn": loss_fn,
            "loss_config": loss_cfg,
            "standardizer": standardizer,
            "waveform_source": resolved_source,
            "history": history,
            "stopped_early": stopped_early,
            "cancelled": cancelled,
            "final_checkpoint_pt": str(final_ckpt_path) if final_ckpt_path is not None else None,
        }
        return artifacts, best_val_eval, early_stopper.best_score, early_stopper.best_epoch

    def run(
        self,
        splits: dict[str, ManagedDatasetBundle],
        *,
        config: MultiTaskTrainingConfig | None = None,
        output_root: Path | None = None,
        db_session: Session | None = None,
        progress_callback: Callable[[EpochMetricsRecord], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> MultiTaskTrainingReport:
        """Execute full training (with optional train/val-only Optuna tuning) and save all artifacts."""
        cfg = (
            config.model_copy(deep=True)
            if config is not None
            else MultiTaskTrainingConfig.from_app_settings(
                self.settings,
                dataset_name=splits["train"].dataset_name,
                dataset_version=splits["train"].dataset_version,
            )
        )
        _validate_disjoint_splits(splits, require_test=cfg.evaluate_test_after_training)

        base_out = output_root or self.settings.resolve_path(self.settings.model.experiments_dir)
        exp_dir = base_out / cfg.experiment_name
        ckpt_dir = exp_dir / "checkpoints"
        cfg_dir = exp_dir / "configs"
        hist_dir = exp_dir / "history"
        rep_dir = exp_dir / "reports"
        tb_dir = exp_dir / "tensorboard"
        for folder in (ckpt_dir, cfg_dir, hist_dir, rep_dir):
            folder.mkdir(parents=True, exist_ok=True)

        # Optional Optuna hyperparameter tuning: strictly train + val splits; test split untouched.
        tuning_result: OptunaTuningResult | None = None
        if cfg.optuna_tuning is not None:
            tuner = OptunaHyperparameterTuner(self.settings)
            tuning_result, cfg = tuner.tune(
                train_bundle=splits["train"],
                val_bundle=splits["val"],
                base_training_config=cfg,
                tuning_config=cfg.optuna_tuning,
                output_dir=exp_dir / "tuning",
            )

        best_ckpt_path = ckpt_dir / "best_model.pt"
        split_sig = _compute_split_signature(splits)

        artifacts, best_val_eval_in_loop, best_score, best_epoch = self._train_core(
            train_bundle=splits["train"],
            val_bundle=splits["val"],
            config=cfg,
            checkpoint_path=best_ckpt_path,
            tensorboard_dir=tb_dir if cfg.enable_tensorboard else None,
            split_signature=split_sig,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
        )

        # Reload best saved checkpoint for canonical post-training validation & test evaluation.
        predictor = load_model_checkpoint(best_ckpt_path, device=str(artifacts["model"].device))
        loss_fn = MultiTaskCableFaultLoss(config=artifacts["loss_config"]).to(predictor.model.device)

        val_eval, val_preds = evaluate_multitask_model(
            predictor.model,
            splits["val"],
            standardizer=predictor.standardizer,
            loss_fn=loss_fn,
            waveform_source=cfg.waveform_source,
            batch_size=cfg.batch_size,
            split_name="val",
            model_name=cfg.experiment_name,
            save_dir=rep_dir,
        )

        test_eval: MultiTaskEvaluationReport | None = None
        if cfg.evaluate_test_after_training and "test" in splits:
            test_eval, _ = evaluate_multitask_model(
                predictor.model,
                splits["test"],
                standardizer=predictor.standardizer,
                loss_fn=loss_fn,
                waveform_source=cfg.waveform_source,
                batch_size=cfg.batch_size,
                split_name="test",
                model_name=cfg.experiment_name,
                save_dir=rep_dir,
            )

        # Persist configs, normalization stats, split signature, and training curves.
        train_cfg_path = cfg_dir / "training_config.json"
        model_cfg_path = cfg_dir / "model_config.json"
        loss_cfg_path = cfg_dir / "loss_config.json"
        split_ref_path = cfg_dir / "split_reference.json"

        with train_cfg_path.open("w", encoding="utf-8") as handle:
            json.dump(cfg.model_dump(mode="json"), handle, indent=2)
        with model_cfg_path.open("w", encoding="utf-8") as handle:
            json.dump(artifacts["model_config"].model_dump(mode="json"), handle, indent=2)
        with loss_cfg_path.open("w", encoding="utf-8") as handle:
            json.dump(artifacts["loss_config"].model_dump(mode="json"), handle, indent=2)
        with split_ref_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "dataset_name": cfg.dataset_name,
                    "dataset_version": cfg.dataset_version,
                    "split_signature_sha256": split_sig,
                    "split_sizes": {k: len(splits[k].sample_ids) for k in splits},
                    "sample_ids": {k: splits[k].sample_ids for k in splits},
                },
                handle,
                indent=2,
            )

        norm_path: Path | None = None
        if predictor.standardizer is not None:
            norm_path = predictor.standardizer.save(cfg_dir / "normalization_stats.json")

        history: list[EpochMetricsRecord] = artifacts["history"]
        hist_csv_path = hist_dir / "epoch_metrics.csv"
        hist_json_path = hist_dir / "training_history.json"
        pd.DataFrame([h.model_dump(mode="json") for h in history]).to_csv(hist_csv_path, index=False)
        with hist_json_path.open("w", encoding="utf-8") as handle:
            json.dump([h.model_dump(mode="json") for h in history], handle, indent=2)

        saved_paths: dict[str, Any] = {
            "experiment_dir": str(exp_dir),
            "best_checkpoint_pt": str(best_ckpt_path),
            "final_checkpoint_pt": artifacts.get("final_checkpoint_pt"),
            "training_config_json": str(train_cfg_path),
            "model_config_json": str(model_cfg_path),
            "loss_config_json": str(loss_cfg_path),
            "split_reference_json": str(split_ref_path),
            "normalization_stats_json": str(norm_path) if norm_path is not None else None,
            "epoch_metrics_csv": str(hist_csv_path),
            "training_history_json": str(hist_json_path),
            "tensorboard_dir": str(tb_dir) if cfg.enable_tensorboard else None,
            "val_evaluation_json": str(rep_dir / "val_evaluation.json"),
            "val_predictions_csv": str(rep_dir / "val_predictions.csv"),
            "confusion_matrix_val_csv": str(rep_dir / "confusion_matrix_val.csv"),
        }
        if test_eval is not None:
            saved_paths["test_evaluation_json"] = str(rep_dir / "test_evaluation.json")
            saved_paths["test_predictions_csv"] = str(rep_dir / "test_predictions.csv")
            saved_paths["confusion_matrix_test_csv"] = str(rep_dir / "confusion_matrix_test.csv")
        if tuning_result is not None:
            saved_paths["optuna_study_json"] = str(exp_dir / "tuning" / "optuna_study.json")
            saved_paths["optuna_trials_csv"] = str(exp_dir / "tuning" / "optuna_trials.csv")

        registered_sqlite = False
        if db_session is not None:
            m_repo = ModelArtifactRepository(db_session)
            ver_tag = f"{cfg.experiment_name}_{cfg.dataset_version}"
            metrics_blob = (
                test_eval.model_dump(mode="json")
                if test_eval is not None
                else val_eval.model_dump(mode="json")
            )
            if m_repo.get_by_name_version("cnn_bilstm_se_multitask", ver_tag) is None:
                m_repo.create_from_schema(
                    ModelArtifactCreate(
                        name="cnn_bilstm_se_multitask",
                        version=ver_tag,
                        architecture=artifacts["model_config"].architecture,
                        framework="pytorch",
                        artifact_path=str(best_ckpt_path),
                        hyperparameters_json={
                            "training_config": cfg.model_dump(
                                mode="json", exclude={"model_config_override"}
                            ),
                            "model_config": artifacts["model_config"].model_dump(mode="json"),
                        },
                        metrics_json=metrics_blob,
                        is_production=False,
                    )
                )
            registered_sqlite = True

        report_json = rep_dir / "training_report.json"
        saved_paths["training_report_json"] = str(report_json)

        report = MultiTaskTrainingReport(
            experiment_name=cfg.experiment_name,
            dataset_name=cfg.dataset_name,
            dataset_version=cfg.dataset_version,
            waveform_source=artifacts["waveform_source"],
            device_used=str(predictor.model.device),
            split_sizes={k: len(splits[k].sample_ids) for k in splits},
            split_signature_sha256=split_sig,
            epochs_configured=cfg.epochs,
            epochs_completed=len(history),
            best_epoch=best_epoch,
            stopped_early=bool(artifacts["stopped_early"]),
            cancelled=bool(artifacts.get("cancelled", False)),
            monitor_metric=cfg.monitor_metric,
            best_monitored_score=round(float(best_score), 6),
            model_parameters=predictor.model.count_parameters(),
            optuna_tuning=tuning_result,
            validation_evaluation=val_eval,
            test_evaluation=test_eval,
            history=history,
            saved_paths=saved_paths,
            registered_in_sqlite=registered_sqlite,
        )
        with report_json.open("w", encoding="utf-8") as handle:
            json.dump(report.model_dump(mode="json"), handle, indent=2)

        return report
