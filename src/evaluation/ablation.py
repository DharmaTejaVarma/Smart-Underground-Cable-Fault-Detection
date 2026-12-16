"""Model size/latency benchmarking and paired ablation contribution analysis."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import time
from typing import Any

import numpy as np
from pydantic import BaseModel
import torch

from src.models.deep_learning.multi_task_model import CNNBiLSTMSEModel


class ModelEfficiencyRecord(BaseModel):
    """Parameter count, serialized disk footprint, and timed inference latency metrics."""

    model_name: str
    model_family: str
    total_parameters: int | None = None
    trainable_parameters: int | None = None
    model_complexity_note: str
    artifact_size_bytes: int
    artifact_size_mb: float
    inference_device: str
    single_sample_latency_ms: float
    batch_inference_ms: float
    batch_size_tested: int


class AblationEffectRecord(BaseModel):
    """Quantified contribution of an architectural component relative to its paired ablation."""

    component_tested: str
    baseline_variant: str
    augmented_variant: str
    delta_accuracy: float
    delta_macro_f1: float
    delta_localization_mae_km: float | None = None
    delta_localization_rmse_km: float | None = None
    delta_high_r_f1: float
    delta_cable_health_f1: float
    delta_parameters: int | None = None
    delta_single_sample_latency_ms: float
    observed_interpretation: str


def _time_callable(fn: Callable[[], Any], *, warmup: int = 2, repeats: int = 5) -> float:
    """Measure average elapsed wall-clock milliseconds after warmup."""
    for _ in range(max(1, warmup)):
        fn()
    start = time.perf_counter()
    for _ in range(max(1, repeats)):
        fn()
    elapsed_ms = ((time.perf_counter() - start) * 1000.0) / float(max(1, repeats))
    return float(elapsed_ms)


def benchmark_pytorch_model(
    *,
    model_name: str,
    model: CNNBiLSTMSEModel,
    checkpoint_path: Path,
    sample_waveforms_btc: np.ndarray,
) -> ModelEfficiencyRecord:
    """Measure parameter counts, disk footprint, and single/batch inference time for PyTorch models."""
    params = model.count_parameters()
    size_bytes = int(checkpoint_path.stat().st_size) if checkpoint_path.exists() else 0
    device = model.device
    was_training = model.training
    model.eval()

    x_batch = torch.from_numpy(np.ascontiguousarray(sample_waveforms_btc, dtype=np.float32)).to(
        device=device
    )
    x_single = x_batch[:1]

    def _run_batch() -> None:
        with torch.no_grad():
            model(x_batch, input_layout="btc")
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def _run_single() -> None:
        with torch.no_grad():
            model(x_single, input_layout="btc")
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    try:
        single_ms = _time_callable(_run_single, warmup=2, repeats=5)
        batch_ms = _time_callable(_run_batch, warmup=2, repeats=5)
    finally:
        model.train(was_training)

    comp = model.config
    note = (
        f"CNN={comp.use_cnn}, BiLSTM={comp.use_bilstm}, "
        f"SE={comp.use_se_attention}, AuxHeads={comp.use_auxiliary_heads}"
    )
    return ModelEfficiencyRecord(
        model_name=model_name,
        model_family="deep_learning",
        total_parameters=int(params["total_parameters"]),
        trainable_parameters=int(params["trainable_parameters"]),
        model_complexity_note=note,
        artifact_size_bytes=size_bytes,
        artifact_size_mb=round(size_bytes / (1024.0 * 1024.0), 4),
        inference_device=str(device),
        single_sample_latency_ms=round(single_ms, 4),
        batch_inference_ms=round(batch_ms, 4),
        batch_size_tested=int(len(sample_waveforms_btc)),
    )


def benchmark_ml_baseline(
    *,
    model_name: str,
    complexity_note: str,
    artifact_paths: list[Path],
    sample_waveforms: np.ndarray,
    predict_fn: Callable[[np.ndarray], Any],
) -> ModelEfficiencyRecord:
    """Measure serialized artifact size and timed end-to-end feature+inference latency for ML baselines."""
    size_bytes = sum(int(p.stat().st_size) for p in artifact_paths if p.exists())
    single_wf = sample_waveforms[:1]

    single_ms = _time_callable(lambda: predict_fn(single_wf), warmup=1, repeats=3)
    batch_ms = _time_callable(lambda: predict_fn(sample_waveforms), warmup=1, repeats=3)

    return ModelEfficiencyRecord(
        model_name=model_name,
        model_family="traditional_ml",
        total_parameters=None,
        trainable_parameters=None,
        model_complexity_note=complexity_note,
        artifact_size_bytes=size_bytes,
        artifact_size_mb=round(size_bytes / (1024.0 * 1024.0), 4),
        inference_device="cpu",
        single_sample_latency_ms=round(single_ms, 4),
        batch_inference_ms=round(batch_ms, 4),
        batch_size_tested=int(len(sample_waveforms)),
    )


def compute_ablation_effects(
    metrics_by_model: dict[str, dict[str, Any]],
) -> list[AblationEffectRecord]:
    """Compute paired architectural component contributions strictly from measured test metrics."""
    pairs = [
        ("CNN Branch", "bilstm_only", "cnn_bilstm"),
        ("Bi-LSTM Branch", "1d_cnn", "cnn_bilstm"),
        ("Squeeze-and-Excitation Attention", "cnn_bilstm", "cnn_bilstm_se"),
        ("Auxiliary Multi-Task Heads", "cnn_bilstm_se", "full_cnn_bilstm_se_multitask"),
    ]
    results: list[AblationEffectRecord] = []

    for component, base_name, aug_name in pairs:
        if base_name not in metrics_by_model or aug_name not in metrics_by_model:
            continue
        base = metrics_by_model[base_name]
        aug = metrics_by_model[aug_name]

        d_acc = round(float(aug["accuracy"]) - float(base["accuracy"]), 6)
        d_f1 = round(float(aug["macro_f1"]) - float(base["macro_f1"]), 6)
        d_hr_f1 = round(float(aug["high_r_f1"]) - float(base["high_r_f1"]), 6)
        d_health_f1 = round(float(aug["cable_health_f1"]) - float(base["cable_health_f1"]), 6)

        base_mae = base.get("mae_km")
        aug_mae = aug.get("mae_km")
        d_mae = (
            round(float(aug_mae) - float(base_mae), 6)
            if base_mae is not None and aug_mae is not None
            else None
        )
        base_rmse = base.get("rmse_km")
        aug_rmse = aug.get("rmse_km")
        d_rmse = (
            round(float(aug_rmse) - float(base_rmse), 6)
            if base_rmse is not None and aug_rmse is not None
            else None
        )

        p_base = base.get("total_parameters")
        p_aug = aug.get("total_parameters")
        d_params = (
            int(p_aug) - int(p_base) if p_base is not None and p_aug is not None else None
        )
        d_lat = round(
            float(aug["single_sample_latency_ms"]) - float(base["single_sample_latency_ms"]),
            4,
        )

        mae_text = (
            f"MAE delta {d_mae:+.4f} km ({'improved' if d_mae < 0 else 'degraded' if d_mae > 0 else 'unchanged'})"
            if d_mae is not None
            else "MAE delta N/A"
        )
        cls_text = (
            f"Macro-F1 delta {d_f1:+.4f} ({'improved' if d_f1 > 0 else 'decreased' if d_f1 < 0 else 'unchanged'})"
        )
        results.append(
            AblationEffectRecord(
                component_tested=component,
                baseline_variant=base_name,
                augmented_variant=aug_name,
                delta_accuracy=d_acc,
                delta_macro_f1=d_f1,
                delta_localization_mae_km=d_mae,
                delta_localization_rmse_km=d_rmse,
                delta_high_r_f1=d_hr_f1,
                delta_cable_health_f1=d_health_f1,
                delta_parameters=d_params,
                delta_single_sample_latency_ms=d_lat,
                observed_interpretation=(
                    f"Adding {component} ({base_name} -> {aug_name}): {cls_text}, {mae_text}."
                ),
            )
        )

    return results
