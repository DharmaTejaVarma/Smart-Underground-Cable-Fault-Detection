"""Phase 10 evaluation utilities for fault distance-range error analysis."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.models.deep_learning.losses import HEALTHY_CLASS_INDEX


class DistanceRangeConfig(BaseModel):
    """Bin configuration for segmented cable fault localization evaluation."""

    cable_length_km: float = Field(default=10.0, gt=0.0)
    num_bins: int = Field(default=5, ge=2, le=20)
    custom_edges_km: list[float] | None = None

    def resolved_edges(self) -> list[float]:
        """Return monotonically increasing bin boundaries covering `[0, cable_length_km]`."""
        if self.custom_edges_km is not None and len(self.custom_edges_km) >= 2:
            return [float(e) for e in self.custom_edges_km]
        return np.linspace(0.0, self.cable_length_km, self.num_bins + 1).tolist()


class DistanceRangeErrorRow(BaseModel):
    """Fault localization error statistics within a specific cable distance interval."""

    model_name: str
    range_label: str
    min_km: float
    max_km: float
    num_faulted_samples: int
    mae_km: float | None = None
    rmse_km: float | None = None
    median_abs_error_km: float | None = None
    max_error_km: float | None = None
    r2_score: float | None = None


def evaluate_errors_by_distance_range(
    *,
    model_name: str,
    y_true_distance_km: np.ndarray,
    y_pred_distance_km: np.ndarray,
    y_class: np.ndarray,
    config: DistanceRangeConfig | None = None,
) -> list[DistanceRangeErrorRow]:
    """Compute localization MAE, RMSE, median error, max error, and R² per distance interval."""
    cfg = config or DistanceRangeConfig()
    edges = cfg.resolved_edges()

    y_t_all = np.asarray(y_true_distance_km, dtype=np.float64)
    y_p_all = np.asarray(y_pred_distance_km, dtype=np.float64)
    y_c_all = np.asarray(y_class, dtype=np.int64)

    valid_fault = (y_c_all != HEALTHY_CLASS_INDEX) & (~np.isnan(y_t_all)) & (~np.isnan(y_p_all))
    rows: list[DistanceRangeErrorRow] = []

    num_intervals = len(edges) - 1
    for i in range(num_intervals):
        lo = float(edges[i])
        hi = float(edges[i + 1])
        is_last = i == (num_intervals - 1)
        if is_last:
            in_bin = valid_fault & (y_t_all >= lo) & (y_t_all <= hi)
        else:
            in_bin = valid_fault & (y_t_all >= lo) & (y_t_all < hi)

        count = int(np.sum(in_bin))
        label = f"{lo:.1f}-{hi:.1f} km"
        if count == 0:
            rows.append(
                DistanceRangeErrorRow(
                    model_name=model_name,
                    range_label=label,
                    min_km=round(lo, 4),
                    max_km=round(hi, 4),
                    num_faulted_samples=0,
                )
            )
            continue

        yt = y_t_all[in_bin]
        yp = y_p_all[in_bin]
        abs_errs = np.abs(yt - yp)
        mae = float(mean_absolute_error(yt, yp))
        rmse = float(np.sqrt(mean_squared_error(yt, yp)))
        med = float(np.median(abs_errs))
        max_e = float(np.max(abs_errs))
        r2 = float(r2_score(yt, yp)) if count >= 2 and np.std(yt) > 1e-9 else None

        rows.append(
            DistanceRangeErrorRow(
                model_name=model_name,
                range_label=label,
                min_km=round(lo, 4),
                max_km=round(hi, 4),
                num_faulted_samples=count,
                mae_km=round(mae, 6),
                rmse_km=round(rmse, 6),
                median_abs_error_km=round(med, 6),
                max_error_km=round(max_e, 6),
                r2_score=round(r2, 6) if r2 is not None else None,
            )
        )

    return rows
