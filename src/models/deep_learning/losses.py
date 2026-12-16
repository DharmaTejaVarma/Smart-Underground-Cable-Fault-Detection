"""Multi-task objective functions, target derivation, and epoch loss tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.exceptions import DomainValidationError
from src.dataset.labeling import CLASS_TO_INDEX, OPERATING_CLASS_ORDER, OperatingClass

if TYPE_CHECKING:
    from src.models.deep_learning.multi_task_model import MultiTaskModelOutput

HEALTHY_CLASS_INDEX: int = CLASS_TO_INDEX[OperatingClass.HEALTHY]
HIGH_R_CLASS_INDEX: int = CLASS_TO_INDEX[OperatingClass.HIGH_R]

DistanceLossType = Literal["smooth_l1", "mse", "l1"]


class MultiTaskLossConfig(BaseModel):
    """Configurable loss weights and component settings for all four model heads."""

    classification_weight: float = Field(default=1.0, gt=0.0)
    localization_weight: float = Field(default=1.0, gt=0.0)
    high_r_weight: float = Field(default=0.5, ge=0.0)
    health_weight: float = Field(default=0.5, ge=0.0)
    distance_loss_type: DistanceLossType = "smooth_l1"
    huber_beta: float = Field(default=1.0, gt=0.0)
    label_smoothing: float = Field(default=0.0, ge=0.0, lt=0.5)
    focal_gamma: float = Field(default=0.0, ge=0.0)
    class_weights: list[float] | None = None
    high_r_pos_weight: float = Field(default=1.0, gt=0.0)
    health_pos_weight: float = Field(default=1.0, gt=0.0)
    normalize_distance_target: bool = False
    cable_length_km: float = Field(default=10.0, gt=0.0)
    num_fault_classes: int = Field(default=len(OPERATING_CLASS_ORDER), gt=1)


@dataclass(frozen=True)
class MultiTaskTargets:
    """Consistently derived ground-truth targets for all four multi-task heads."""

    fault_class: torch.Tensor
    distance_km: torch.Tensor
    distance_mask: torch.Tensor
    is_high_r: torch.Tensor
    is_healthy: torch.Tensor
    is_faulted: torch.Tensor


@dataclass(frozen=True)
class MultiTaskLossOutput:
    """Individual and weighted total multi-task loss breakdown for a single batch."""

    total_loss: torch.Tensor
    fault_class_loss: torch.Tensor
    distance_loss: torch.Tensor
    high_r_loss: torch.Tensor
    cable_health_loss: torch.Tensor
    num_fault_samples: int
    num_healthy_samples: int

    def as_dict(self) -> dict[str, Any]:
        """Return detached scalar metrics for logging and epoch aggregation."""
        return {
            "total_loss": float(self.total_loss.detach().cpu().item()),
            "fault_class_loss": float(self.fault_class_loss.detach().cpu().item()),
            "distance_loss": float(self.distance_loss.detach().cpu().item()),
            "high_r_loss": float(self.high_r_loss.detach().cpu().item()),
            "cable_health_loss": float(self.cable_health_loss.detach().cpu().item()),
            "num_fault_samples": self.num_fault_samples,
            "num_healthy_samples": self.num_healthy_samples,
        }


def derive_multitask_targets(
    fault_class: torch.Tensor,
    distance_km: torch.Tensor | None = None,
    *,
    num_fault_classes: int = len(OPERATING_CLASS_ORDER),
) -> MultiTaskTargets:
    """Derive High-R, cable health, and masked distance targets from the 6-class label.

    Class convention (aligned with ``src.dataset.labeling.CLASS_TO_INDEX``):
        - ``0``: ``HEALTHY`` -> ``is_healthy=1.0``, ``is_high_r=0.0``, ``distance_mask=False``
        - ``1..4``: ``LG, LL, LLG, LLL`` -> ``is_healthy=0.0``, ``is_high_r=0.0``, ``distance_mask=True``
        - ``5``: ``HIGH_R`` -> ``is_healthy=0.0``, ``is_high_r=1.0``, ``distance_mask=True``

    For Healthy samples, ``distance_km`` may be ``NaN`` or any placeholder value; it is
    strictly excluded from distance loss and gradient computation via ``distance_mask``.
    """
    if not isinstance(fault_class, torch.Tensor):
        raise DomainValidationError("fault_class targets must be a torch.Tensor.")
    if fault_class.ndim != 1 or fault_class.shape[0] <= 0:
        raise DomainValidationError(
            f"fault_class must be a non-empty 1D tensor, got shape {tuple(fault_class.shape)}."
        )
    if fault_class.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise DomainValidationError(
            f"fault_class must have an integer dtype, got {fault_class.dtype}."
        )
    if int(fault_class.min().item()) < 0 or int(fault_class.max().item()) >= num_fault_classes:
        raise DomainValidationError(
            f"fault_class indices must lie in [0, {num_fault_classes - 1}].",
            details={
                "min_index": int(fault_class.min().item()),
                "max_index": int(fault_class.max().item()),
            },
        )

    batch_size = fault_class.shape[0]
    device = fault_class.device
    fault_class_long = fault_class.to(dtype=torch.long)

    is_healthy_bool = fault_class_long == HEALTHY_CLASS_INDEX
    is_faulted_bool = ~is_healthy_bool
    is_high_r = (fault_class_long == HIGH_R_CLASS_INDEX).to(dtype=torch.float32)
    is_healthy = is_healthy_bool.to(dtype=torch.float32)
    is_faulted = is_faulted_bool.to(dtype=torch.float32)

    if distance_km is None:
        if bool(is_faulted_bool.any().item()):
            raise DomainValidationError(
                "distance_km tensor is required whenever fault samples are present in the batch."
            )
        clean_distance = torch.zeros(batch_size, dtype=torch.float32, device=device)
        distance_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
    else:
        if not isinstance(distance_km, torch.Tensor):
            raise DomainValidationError("distance_km targets must be a torch.Tensor.")
        if distance_km.ndim != 1 or distance_km.shape[0] != batch_size:
            raise DomainValidationError(
                f"distance_km must be 1D of length {batch_size}, got shape {tuple(distance_km.shape)}."
            )
        if not distance_km.is_floating_point():
            distance_km = distance_km.to(dtype=torch.float32)
        if bool(is_faulted_bool.any().item()):
            fault_distances = distance_km[is_faulted_bool]
            if not torch.isfinite(fault_distances).all():
                raise DomainValidationError(
                    "Fault samples must have finite distance_km targets (NaN/Inf found on faulted rows)."
                )
            if bool((fault_distances < 0.0).any().item()):
                raise DomainValidationError(
                    "Fault distance_km targets cannot be negative for faulted rows."
                )

        distance_mask = is_faulted_bool
        clean_distance = torch.where(
            distance_mask,
            distance_km.to(dtype=torch.float32),
            torch.zeros_like(distance_km, dtype=torch.float32),
        )

    return MultiTaskTargets(
        fault_class=fault_class_long,
        distance_km=clean_distance,
        distance_mask=distance_mask,
        is_high_r=is_high_r,
        is_healthy=is_healthy,
        is_faulted=is_faulted,
    )


class MultiTaskCableFaultLoss(nn.Module):
    """Multi-task objective combining 6-class CE, masked distance regression, and binary BCE losses."""

    def __init__(
        self,
        *,
        classification_weight: float = 1.0,
        localization_weight: float = 1.0,
        high_r_weight: float = 0.5,
        health_weight: float = 0.5,
        distance_loss_type: DistanceLossType = "smooth_l1",
        huber_beta: float = 1.0,
        label_smoothing: float = 0.0,
        focal_gamma: float = 0.0,
        class_weights: list[float] | None = None,
        high_r_pos_weight: float = 1.0,
        health_pos_weight: float = 1.0,
        normalize_distance_target: bool = False,
        cable_length_km: float = 10.0,
        num_fault_classes: int = len(OPERATING_CLASS_ORDER),
        config: MultiTaskLossConfig | None = None,
    ) -> None:
        super().__init__()
        if config is not None:
            self.config = config
        else:
            self.config = MultiTaskLossConfig(
                classification_weight=classification_weight,
                localization_weight=localization_weight,
                high_r_weight=high_r_weight,
                health_weight=health_weight,
                distance_loss_type=distance_loss_type,
                huber_beta=huber_beta,
                label_smoothing=label_smoothing,
                focal_gamma=focal_gamma,
                class_weights=class_weights,
                high_r_pos_weight=high_r_pos_weight,
                health_pos_weight=health_pos_weight,
                normalize_distance_target=normalize_distance_target,
                cable_length_km=cable_length_km,
                num_fault_classes=num_fault_classes,
            )

        self.classification_weight = self.config.classification_weight
        self.localization_weight = self.config.localization_weight
        self.high_r_weight = self.config.high_r_weight
        self.health_weight = self.config.health_weight
        self.distance_loss_type = self.config.distance_loss_type
        self.num_fault_classes = self.config.num_fault_classes

        cls_w = (
            torch.tensor(self.config.class_weights, dtype=torch.float32)
            if self.config.class_weights is not None
            else None
        )
        if cls_w is not None:
            self.register_buffer("_cls_weight", cls_w)
        else:
            self._cls_weight = None
        self.register_buffer("_hr_pos_weight", torch.tensor([self.config.high_r_pos_weight], dtype=torch.float32))
        self.register_buffer("_hl_pos_weight", torch.tensor([self.config.health_pos_weight], dtype=torch.float32))
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=self.config.label_smoothing)

    def _elementwise_distance_loss(
        self,
        pred_distance_km: torch.Tensor,
        safe_target_km: torch.Tensor,
    ) -> torch.Tensor:
        scale = self.config.cable_length_km if self.config.normalize_distance_target else 1.0
        p = pred_distance_km / scale
        t = safe_target_km / scale
        if self.distance_loss_type == "smooth_l1":
            return F.smooth_l1_loss(
                p,
                t,
                reduction="none",
                beta=self.config.huber_beta,
            )
        if self.distance_loss_type == "mse":
            return F.mse_loss(p, t, reduction="none")
        return F.l1_loss(p, t, reduction="none")

    def forward(
        self,
        outputs: MultiTaskModelOutput,
        targets: MultiTaskTargets,
    ) -> MultiTaskLossOutput:
        """Compute joint loss while strictly masking distance regression on Healthy samples."""
        if self.config.focal_gamma > 0.0 or self._cls_weight is not None:
            per_sample_ce = F.cross_entropy(
                outputs.fault_class_logits,
                targets.fault_class,
                weight=self._cls_weight,
                reduction="none",
                label_smoothing=self.config.label_smoothing,
            )
            if self.config.focal_gamma > 0.0:
                log_pt = -F.cross_entropy(
                    outputs.fault_class_logits,
                    targets.fault_class,
                    reduction="none",
                )
                pt = torch.exp(log_pt)
                per_sample_ce = ((1.0 - pt) ** self.config.focal_gamma) * per_sample_ce
            fault_class_loss = per_sample_ce.mean()
        else:
            fault_class_loss = self.ce_loss(outputs.fault_class_logits, targets.fault_class)

        high_r_loss = F.binary_cross_entropy_with_logits(
            outputs.high_r_logit,
            targets.is_high_r,
            pos_weight=self._hr_pos_weight,
        )
        cable_health_loss = F.binary_cross_entropy_with_logits(
            outputs.cable_health_logit,
            targets.is_healthy,
            pos_weight=self._hl_pos_weight,
        )

        mask = targets.distance_mask
        num_fault_samples = int(mask.sum().item())
        num_healthy_samples = int((~mask).sum().item())

        if num_fault_samples > 0:
            safe_target = torch.where(
                mask,
                targets.distance_km.to(dtype=outputs.distance_km.dtype),
                torch.zeros_like(outputs.distance_km),
            )
            elementwise_dist = self._elementwise_distance_loss(outputs.distance_km, safe_target)
            mask_float = mask.to(dtype=elementwise_dist.dtype)
            distance_loss = (elementwise_dist * mask_float).sum() / float(num_fault_samples)
        else:
            # Connected zero tensor preserves autograd graph safety without any parameter gradient.
            distance_loss = outputs.distance_km.sum() * 0.0

        total_loss = (
            self.classification_weight * fault_class_loss
            + self.localization_weight * distance_loss
            + self.high_r_weight * high_r_loss
            + self.health_weight * cable_health_loss
        )
        return MultiTaskLossOutput(
            total_loss=total_loss,
            fault_class_loss=fault_class_loss,
            distance_loss=distance_loss,
            high_r_loss=high_r_loss,
            cable_health_loss=cable_health_loss,
            num_fault_samples=num_fault_samples,
            num_healthy_samples=num_healthy_samples,
        )


class LossEpochTracker:
    """Sample-weighted accumulator tracking total and individual task losses across batches."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Clear accumulated batch totals for a new epoch."""
        self.total_samples = 0
        self.total_fault_samples = 0
        self.total_healthy_samples = 0
        self._sum_total_loss = 0.0
        self._sum_fault_class_loss = 0.0
        self._sum_distance_loss = 0.0
        self._sum_high_r_loss = 0.0
        self._sum_cable_health_loss = 0.0

    def update(self, loss_out: MultiTaskLossOutput, *, batch_size: int) -> None:
        """Accumulate losses weighted cleanly by sample / faulted sample counts."""
        n = int(batch_size)
        n_fault = int(loss_out.num_fault_samples)
        n_healthy = int(loss_out.num_healthy_samples)

        self.total_samples += n
        self.total_fault_samples += n_fault
        self.total_healthy_samples += n_healthy

        scalars = loss_out.as_dict()
        self._sum_total_loss += scalars["total_loss"] * n
        self._sum_fault_class_loss += scalars["fault_class_loss"] * n
        self._sum_distance_loss += scalars["distance_loss"] * n_fault
        self._sum_high_r_loss += scalars["high_r_loss"] * n
        self._sum_cable_health_loss += scalars["cable_health_loss"] * n

    def compute(self) -> dict[str, float]:
        """Return epoch-level mean total and per-task losses."""
        if self.total_samples == 0:
            return {
                "total_loss": 0.0,
                "fault_class_loss": 0.0,
                "distance_loss": 0.0,
                "high_r_loss": 0.0,
                "cable_health_loss": 0.0,
                "num_samples": 0,
                "num_fault_samples": 0,
                "num_healthy_samples": 0,
            }
        mean_dist = (
            self._sum_distance_loss / self.total_fault_samples
            if self.total_fault_samples > 0
            else 0.0
        )
        return {
            "total_loss": round(self._sum_total_loss / self.total_samples, 6),
            "fault_class_loss": round(self._sum_fault_class_loss / self.total_samples, 6),
            "distance_loss": round(mean_dist, 6),
            "high_r_loss": round(self._sum_high_r_loss / self.total_samples, 6),
            "cable_health_loss": round(self._sum_cable_health_loss / self.total_samples, 6),
            "num_samples": self.total_samples,
            "num_fault_samples": self.total_fault_samples,
            "num_healthy_samples": self.total_healthy_samples,
        }
