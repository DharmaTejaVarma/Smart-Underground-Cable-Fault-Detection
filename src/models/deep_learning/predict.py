"""Inference, channel standardization, and checkpoint persistence for CNN–BiLSTM–SE."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
import torch

from src.core.exceptions import DomainValidationError, NotFoundError
from src.dataset.labeling import INDEX_TO_CLASS, OPERATING_CLASS_ORDER
from src.dataset.loader import ManagedDatasetBundle
from src.models.deep_learning._tensor_utils import InputLayout, resolve_torch_device
from src.models.deep_learning.losses import HEALTHY_CLASS_INDEX, MultiTaskLossConfig
from src.models.deep_learning.multi_task_model import CNNBiLSTMSEModel, MultiTaskModelConfig

WaveformSource = Literal["auto_processed_first", "processed", "raw"]


def select_bundle_waveforms(
    bundle: ManagedDatasetBundle,
    waveform_source: WaveformSource = "auto_processed_first",
) -> tuple[np.ndarray, str]:
    """Select processed and/or raw waveforms from a ``ManagedDatasetBundle``."""
    if waveform_source == "processed":
        if bundle.X_processed is None:
            raise DomainValidationError(
                f"Dataset '{bundle.dataset_name}' does not contain processed waveforms."
            )
        return bundle.X_processed, "processed"

    if waveform_source == "raw":
        if bundle.X_raw is None:
            raise DomainValidationError(
                f"Dataset '{bundle.dataset_name}' does not contain raw waveforms."
            )
        return bundle.X_raw, "raw"

    if bundle.X_processed is not None:
        return bundle.X_processed, "processed"
    if bundle.X_raw is not None:
        return bundle.X_raw, "raw"

    raise DomainValidationError(
        f"Dataset '{bundle.dataset_name}' contains neither processed nor raw waveforms."
    )


class ChannelStandardizer(BaseModel):
    """Per-channel z-score normalizer fitted strictly on training waveforms."""

    mean: list[float]
    std: list[float]
    epsilon: float = Field(default=1e-8, gt=0.0)
    num_channels: int = Field(default=6, gt=0)

    @classmethod
    def fit(
        cls,
        train_waveforms: np.ndarray,
        *,
        epsilon: float = 1e-8,
        symmetric_groups: tuple[tuple[int, ...], ...] | None = None,
    ) -> "ChannelStandardizer":
        """Compute per-channel or phase-group-pooled mean/std across `(N, T, C)` training data."""
        arr = np.asarray(train_waveforms, dtype=np.float64)
        if arr.ndim != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
            raise DomainValidationError(
                f"Expected 3D waveform array (N, T, C) to fit standardizer, got shape {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise DomainValidationError("Cannot fit ChannelStandardizer on NaN/Inf waveforms.")

        if symmetric_groups is not None:
            ch_mean = np.zeros(arr.shape[2], dtype=np.float64)
            ch_std = np.ones(arr.shape[2], dtype=np.float64)
            for grp in symmetric_groups:
                grp_rms = float(np.sqrt(np.mean(np.square(arr[:, :, list(grp)]))))
                safe_grp_std = grp_rms if grp_rms >= epsilon else 1.0
                for c_idx in grp:
                    ch_std[c_idx] = safe_grp_std
            return cls(
                mean=[float(v) for v in ch_mean.tolist()],
                std=[float(v) for v in ch_std.tolist()],
                epsilon=epsilon,
                num_channels=int(arr.shape[2]),
            )

        ch_mean = np.mean(arr, axis=(0, 1))
        ch_std = np.std(arr, axis=(0, 1))
        safe_std = np.where(ch_std < epsilon, 1.0, ch_std)
        return cls(
            mean=[float(v) for v in ch_mean.tolist()],
            std=[float(v) for v in safe_std.tolist()],
            epsilon=epsilon,
            num_channels=int(arr.shape[2]),
        )

    def transform(self, waveforms: np.ndarray) -> np.ndarray:
        """Apply frozen training-set z-score scaling to `(N, T, C)` or `(T, C)` waveforms."""
        arr = np.asarray(waveforms, dtype=np.float32)
        added_batch = False
        if arr.ndim == 2:
            arr = arr[np.newaxis, ...]
            added_batch = True
        if arr.ndim != 3 or arr.shape[2] != self.num_channels:
            raise DomainValidationError(
                f"Expected shape (N, T, {self.num_channels}) for standardization, got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise DomainValidationError("Input waveforms contain NaN or Inf before standardization.")

        mean_arr = np.asarray(self.mean, dtype=np.float32).reshape(1, 1, self.num_channels)
        std_arr = np.asarray(self.std, dtype=np.float32).reshape(1, 1, self.num_channels)
        scaled = ((arr - mean_arr) / std_arr).astype(np.float32)
        return scaled[0] if added_batch else scaled

    def save(self, path: str | Path) -> Path:
        """Persist normalization parameters to JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(self.model_dump(mode="json"), handle, indent=2)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "ChannelStandardizer":
        """Load saved normalization parameters from JSON."""
        in_path = Path(path)
        if not in_path.exists():
            raise NotFoundError(f"ChannelStandardizer file not found: {in_path}")
        with in_path.open("r", encoding="utf-8") as handle:
            return cls(**json.load(handle))


@dataclass(frozen=True)
class CheckpointMetadata:
    """Metadata bundled alongside saved PyTorch weights."""

    best_epoch: int
    best_val_metrics: dict[str, Any]
    dataset_name: str
    dataset_version: str
    split_signature_sha256: str
    waveform_source: str
    created_at_utc: str
    torch_version: str
    high_r_threshold: float = 0.5
    health_threshold: float = 0.5


def save_model_checkpoint(
    checkpoint_path: str | Path,
    *,
    model: CNNBiLSTMSEModel,
    loss_config: MultiTaskLossConfig,
    standardizer: ChannelStandardizer | None,
    best_epoch: int,
    best_val_metrics: dict[str, Any],
    dataset_name: str = "cable_fault_dataset",
    dataset_version: str = "v1.0.0",
    split_signature_sha256: str = "",
    waveform_source: str = "raw",
    high_r_threshold: float = 0.5,
    health_threshold: float = 0.5,
) -> Path:
    """Save best model weights, architectural config, loss config, and training normalizer."""
    out_path = Path(checkpoint_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": model.config.model_dump(mode="json"),
        "loss_config": loss_config.model_dump(mode="json"),
        "channel_standardizer": standardizer.model_dump(mode="json") if standardizer is not None else None,
        "best_epoch": int(best_epoch),
        "best_val_metrics": best_val_metrics,
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "split_signature_sha256": split_signature_sha256,
        "waveform_source": waveform_source,
        "high_r_threshold": float(high_r_threshold),
        "health_threshold": float(health_threshold),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
    }
    torch.save(payload, out_path)
    return out_path


def load_model_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: str = "auto",
) -> "CableFaultPredictor":
    """Load a saved CNN–BiLSTM–SE checkpoint and construct a ready-to-predict ``CableFaultPredictor``."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise NotFoundError(f"Model checkpoint not found: {ckpt_file}", details={"path": str(ckpt_file)})

    target_device = resolve_torch_device(device)
    payload = torch.load(ckpt_file, map_location=target_device, weights_only=False)

    model_cfg = MultiTaskModelConfig(**payload["model_config"])
    model_cfg.device = str(target_device)
    model = CNNBiLSTMSEModel(model_cfg).to(target_device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    std_raw = payload.get("channel_standardizer")
    standardizer = ChannelStandardizer(**std_raw) if std_raw is not None else None
    loss_cfg = (
        MultiTaskLossConfig(**payload["loss_config"])
        if payload.get("loss_config") is not None
        else MultiTaskLossConfig()
    )
    meta = CheckpointMetadata(
        best_epoch=int(payload.get("best_epoch", 0)),
        best_val_metrics=dict(payload.get("best_val_metrics", {})),
        dataset_name=str(payload.get("dataset_name", "unknown")),
        dataset_version=str(payload.get("dataset_version", "unknown")),
        split_signature_sha256=str(payload.get("split_signature_sha256", "")),
        waveform_source=str(payload.get("waveform_source", "raw")),
        created_at_utc=str(payload.get("created_at_utc", "")),
        torch_version=str(payload.get("torch_version", "")),
        high_r_threshold=float(payload.get("high_r_threshold", 0.5)),
        health_threshold=float(payload.get("health_threshold", 0.5)),
    )
    return CableFaultPredictor(
        model=model,
        standardizer=standardizer,
        loss_config=loss_cfg,
        checkpoint_metadata=meta,
    )


@dataclass
class BatchPredictionResult:
    """Structured predictions across all four output heads for a batch of waveforms."""

    sample_ids: list[str]
    fault_class_logits: np.ndarray
    fault_class_probs: np.ndarray
    predicted_class_index: np.ndarray
    predicted_class_names: list[str]
    distance_km_raw: np.ndarray
    distance_km_masked: np.ndarray
    high_r_logit: np.ndarray
    high_r_prob: np.ndarray
    high_r_pred: np.ndarray
    cable_health_logit: np.ndarray
    cable_healthy_prob: np.ndarray
    cable_faulted_prob: np.ndarray
    cable_health_pred: np.ndarray

    def to_dataframe(
        self,
        *,
        y_class_true: np.ndarray | None = None,
        y_distance_true_km: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Convert predictions (and optional ground truths) into an exportable DataFrame."""
        class_labels = [op.value for op in OPERATING_CLASS_ORDER]
        rows: list[dict[str, Any]] = []
        for idx, sid in enumerate(self.sample_ids):
            pred_idx = int(self.predicted_class_index[idx])
            dist_masked = self.distance_km_masked[idx]
            row: dict[str, Any] = {
                "sample_id": sid,
                "predicted_class_index": pred_idx,
                "predicted_class": self.predicted_class_names[idx],
                "classification_confidence": round(float(np.max(self.fault_class_probs[idx])), 6),
                "predicted_distance_km_raw": round(float(self.distance_km_raw[idx]), 6),
                "predicted_distance_km_masked": (
                    None if np.isnan(dist_masked) else round(float(dist_masked), 6)
                ),
                "high_r_prob": round(float(self.high_r_prob[idx]), 6),
                "high_r_pred": int(self.high_r_pred[idx]),
                "cable_healthy_prob": round(float(self.cable_healthy_prob[idx]), 6),
                "cable_faulted_prob": round(float(self.cable_faulted_prob[idx]), 6),
                "cable_health_pred": int(self.cable_health_pred[idx]),
            }
            for cls_i, cls_name in enumerate(class_labels):
                row[f"prob_{cls_name}"] = round(float(self.fault_class_probs[idx, cls_i]), 6)

            if y_class_true is not None:
                true_cls_idx = int(y_class_true[idx])
                row["true_class_index"] = true_cls_idx
                row["true_class"] = INDEX_TO_CLASS[true_cls_idx].value
                row["true_high_r"] = int(true_cls_idx == 5)
                row["true_cable_healthy"] = int(true_cls_idx == HEALTHY_CLASS_INDEX)
            if y_distance_true_km is not None:
                true_d = y_distance_true_km[idx]
                if np.isnan(true_d):
                    row["true_distance_km"] = None
                    row["abs_distance_error_km"] = None
                else:
                    row["true_distance_km"] = round(float(true_d), 6)
                    row["abs_distance_error_km"] = round(
                        abs(float(true_d) - float(self.distance_km_raw[idx])), 6
                    )
            rows.append(row)
        return pd.DataFrame(rows)

    def save(
        self,
        output_path: str | Path,
        *,
        y_class_true: np.ndarray | None = None,
        y_distance_true_km: np.ndarray | None = None,
    ) -> Path:
        """Persist predictions table cleanly to CSV."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df = self.to_dataframe(
            y_class_true=y_class_true,
            y_distance_true_km=y_distance_true_km,
        )
        df.to_csv(out, index=False)
        return out


class CableFaultPredictor:
    """Inference wrapper for trained ``CNNBiLSTMSEModel`` models and checkpoints."""

    def __init__(
        self,
        model: CNNBiLSTMSEModel,
        *,
        standardizer: ChannelStandardizer | None = None,
        loss_config: MultiTaskLossConfig | None = None,
        checkpoint_metadata: CheckpointMetadata | None = None,
    ) -> None:
        self.model = model
        self.standardizer = standardizer
        self.loss_config = loss_config
        self.checkpoint_metadata = checkpoint_metadata

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        device: str = "auto",
    ) -> "CableFaultPredictor":
        """Convenience factory loading weights + normalizer directly from a ``.pt`` checkpoint."""
        return load_model_checkpoint(checkpoint_path, device=device)

    def predict_array(
        self,
        waveforms: np.ndarray,
        *,
        sample_ids: list[str] | None = None,
        input_layout: InputLayout | None = None,
        batch_size: int = 64,
        high_r_threshold: float | None = None,
        health_threshold: float | None = None,
        clamp_distance: bool = True,
    ) -> BatchPredictionResult:
        """Run batched forward inference on raw or pre-normalized waveform arrays."""
        arr = np.asarray(waveforms, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[np.newaxis, ...]
        if arr.ndim != 3 or arr.shape[0] <= 0:
            raise DomainValidationError(
                f"Expected 3D waveform batch (N, T, C) or (N, C, T), got shape {arr.shape}."
            )

        effective_layout = input_layout or self.model.config.input_layout
        if effective_layout == "bct":
            arr_btc = np.transpose(arr, (0, 2, 1))
        else:
            arr_btc = arr

        if self.standardizer is not None:
            arr_btc = self.standardizer.transform(arr_btc)

        n = arr_btc.shape[0]
        resolved_ids = sample_ids if sample_ids is not None else [f"sample_{i:05d}" for i in range(n)]
        if len(resolved_ids) != n:
            raise DomainValidationError(
                f"sample_ids count ({len(resolved_ids)}) does not match batch size ({n})."
            )

        cls_logits_chunks: list[np.ndarray] = []
        dist_chunks: list[np.ndarray] = []
        hr_logits_chunks: list[np.ndarray] = []
        health_logits_chunks: list[np.ndarray] = []

        device = self.model.device
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                for start in range(0, n, max(1, batch_size)):
                    batch_np = arr_btc[start : start + max(1, batch_size)]
                    batch_tensor = torch.from_numpy(np.ascontiguousarray(batch_np)).to(
                        device=device, dtype=torch.float32
                    )
                    out = self.model(batch_tensor, input_layout="btc")
                    cls_logits_chunks.append(out.fault_class_logits.detach().cpu().numpy())
                    dist_chunks.append(out.distance_km.detach().cpu().numpy())
                    hr_logits_chunks.append(out.high_r_logit.detach().cpu().numpy())
                    health_logits_chunks.append(out.cable_health_logit.detach().cpu().numpy())
        finally:
            self.model.train(was_training)

        cls_logits = np.concatenate(cls_logits_chunks, axis=0)
        dist_raw = np.concatenate(dist_chunks, axis=0)
        hr_logits = np.concatenate(hr_logits_chunks, axis=0)
        health_logits = np.concatenate(health_logits_chunks, axis=0)

        with torch.no_grad():
            cls_probs = torch.softmax(torch.from_numpy(cls_logits), dim=-1).numpy()
            hr_probs = torch.sigmoid(torch.from_numpy(hr_logits)).numpy()
            healthy_probs = torch.sigmoid(torch.from_numpy(health_logits)).numpy()

        pred_cls_idx = np.argmax(cls_probs, axis=-1).astype(np.int64)
        pred_cls_names = [
            INDEX_TO_CLASS[int(i)].value if int(i) in INDEX_TO_CLASS else f"CLASS_{int(i)}"
            for i in pred_cls_idx.tolist()
        ]

        dist_clamped = (
            np.clip(dist_raw, 0.0, self.model.config.cable_length_km)
            if clamp_distance
            else dist_raw.copy()
        )
        dist_masked = np.where(
            pred_cls_idx == HEALTHY_CLASS_INDEX,
            np.nan,
            dist_clamped,
        ).astype(np.float64)

        resolved_hr_thr = (
            float(high_r_threshold)
            if high_r_threshold is not None
            else (self.checkpoint_metadata.high_r_threshold if self.checkpoint_metadata is not None else 0.5)
        )
        resolved_hl_thr = (
            float(health_threshold)
            if health_threshold is not None
            else (self.checkpoint_metadata.health_threshold if self.checkpoint_metadata is not None else 0.5)
        )

        return BatchPredictionResult(
            sample_ids=resolved_ids,
            fault_class_logits=cls_logits,
            fault_class_probs=cls_probs,
            predicted_class_index=pred_cls_idx,
            predicted_class_names=pred_cls_names,
            distance_km_raw=dist_clamped.astype(np.float64),
            distance_km_masked=dist_masked,
            high_r_logit=hr_logits,
            high_r_prob=hr_probs,
            high_r_pred=(hr_probs >= resolved_hr_thr).astype(np.int64),
            cable_health_logit=health_logits,
            cable_healthy_prob=healthy_probs,
            cable_faulted_prob=(1.0 - healthy_probs),
            cable_health_pred=(healthy_probs >= resolved_hl_thr).astype(np.int64),
        )

    def predict_bundle(
        self,
        bundle: ManagedDatasetBundle,
        *,
        waveform_source: WaveformSource = "auto_processed_first",
        batch_size: int = 64,
        high_r_threshold: float | None = None,
        health_threshold: float | None = None,
        clamp_distance: bool = True,
    ) -> BatchPredictionResult:
        """Predict all samples in a Phase 6 ``ManagedDatasetBundle``."""
        effective_source = waveform_source
        if (
            waveform_source == "auto_processed_first"
            and self.checkpoint_metadata is not None
            and self.checkpoint_metadata.waveform_source in ("raw", "processed")
        ):
            effective_source = self.checkpoint_metadata.waveform_source  # type: ignore[assignment]
        waveforms, _ = select_bundle_waveforms(bundle, waveform_source=effective_source)
        return self.predict_array(
            waveforms,
            sample_ids=list(bundle.sample_ids),
            input_layout="btc",
            batch_size=batch_size,
            high_r_threshold=high_r_threshold,
            health_threshold=health_threshold,
            clamp_distance=clamp_distance,
        )

    def predict_single(
        self,
        waveform: np.ndarray,
        *,
        sample_id: str = "single_sample",
        input_layout: InputLayout = "btc",
        high_r_threshold: float | None = None,
        health_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Run inference on a single waveform `(T, 6)` or `(6, T)` and return JSON-safe dict."""
        arr = np.asarray(waveform, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[np.newaxis, ...]
        batch_res = self.predict_array(
            arr,
            sample_ids=[sample_id],
            input_layout=input_layout,
            batch_size=1,
            high_r_threshold=high_r_threshold,
            health_threshold=health_threshold,
        )
        dist_m = batch_res.distance_km_masked[0]
        probs_map = {
            INDEX_TO_CLASS[i].value: round(float(batch_res.fault_class_probs[0, i]), 6)
            for i in range(batch_res.fault_class_probs.shape[1])
            if i in INDEX_TO_CLASS
        }
        return {
            "sample_id": sample_id,
            "predicted_class": batch_res.predicted_class_names[0],
            "predicted_class_index": int(batch_res.predicted_class_index[0]),
            "confidence_score": round(float(np.max(batch_res.fault_class_probs[0])), 6),
            "class_probabilities": probs_map,
            "predicted_distance_km": None if np.isnan(dist_m) else round(float(dist_m), 6),
            "predicted_distance_km_raw": round(float(batch_res.distance_km_raw[0]), 6),
            "is_high_r": bool(batch_res.high_r_pred[0]),
            "high_r_prob": round(float(batch_res.high_r_prob[0]), 6),
            "is_healthy": bool(batch_res.cable_health_pred[0]),
            "cable_healthy_prob": round(float(batch_res.cable_healthy_prob[0]), 6),
            "cable_faulted_prob": round(float(batch_res.cable_faulted_prob[0]), 6),
        }
