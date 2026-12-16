"""Configurable class balancing strictly forbidden on test data."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.core.exceptions import DomainValidationError
from src.dataset.labeling import OPERATING_CLASS_ORDER
from src.dataset.loader import ManagedDatasetBundle
from src.simulation.base import OperatingClass


class BalancingConfig(BaseModel):
    """Configuration for balancing training (and optionally validation) splits."""

    strategy: Literal["none", "oversample", "undersample", "hybrid_target"] = "oversample"
    target_count_per_class: int | None = Field(default=None, ge=1)
    random_seed: int = Field(ge=0, default=42)
    apply_to_splits: tuple[Literal["train", "val"], ...] = ("train",)


class BalancingReport(BaseModel):
    """Before/after class count summary for a dataset split."""

    split_name: str
    strategy_applied: str
    balanced: bool
    counts_before: dict[str, int]
    counts_after: dict[str, int]
    total_before: int
    total_after: int


class DatasetBalancer:
    """Balances training datasets while strictly protecting the test set."""

    def __init__(self, config: BalancingConfig | None = None) -> None:
        self.config = config or BalancingConfig()

    def balance_split(
        self,
        bundle: ManagedDatasetBundle,
        *,
        split_name: str,
    ) -> tuple[ManagedDatasetBundle, BalancingReport]:
        """Balance a split according to config; raises DomainValidationError for 'test'."""
        normalized_split = split_name.strip().lower()
        if normalized_split in {"test", "testing", "holdout"}:
            raise DomainValidationError(
                "Test set protection violated: test split must never be balanced or augmented.",
                details={"split_name": split_name},
            )

        counts_before = bundle.class_distribution()
        total_before = len(bundle.sample_ids)
        cfg = self.config

        if cfg.strategy == "none" or normalized_split not in cfg.apply_to_splits:
            report = BalancingReport(
                split_name=split_name,
                strategy_applied="none",
                balanced=False,
                counts_before=counts_before,
                counts_after=counts_before,
                total_before=total_before,
                total_after=total_before,
            )
            return bundle, report

        present_classes = sorted(set(int(c) for c in bundle.y_class.tolist()))
        indices_by_cls = {
            c: np.flatnonzero(bundle.y_class == c) for c in present_classes
        }
        class_sizes = [len(idxs) for idxs in indices_by_cls.values()]

        if cfg.strategy == "oversample":
            target = max(class_sizes)
        elif cfg.strategy == "undersample":
            target = min(class_sizes)
        else:
            target = cfg.target_count_per_class or int(round(np.mean(class_sizes)))

        rng = np.random.default_rng(cfg.random_seed)
        selected_indices: list[int] = []
        balanced_ids: list[str] = []
        parent_ids: list[str] = []

        dup_counters: dict[str, int] = {}
        for cls_idx in present_classes:
            cls_indices = indices_by_cls[cls_idx]
            n_curr = len(cls_indices)
            if n_curr == target:
                chosen = cls_indices
            elif n_curr < target:
                extra = rng.choice(cls_indices, size=target - n_curr, replace=True)
                chosen = np.concatenate([cls_indices, extra])
            else:
                chosen = rng.choice(cls_indices, size=target, replace=False)

            for orig_i in chosen.tolist():
                orig_sid = bundle.sample_ids[orig_i]
                cnt = dup_counters.get(orig_sid, 0)
                dup_counters[orig_sid] = cnt + 1
                new_sid = orig_sid if cnt == 0 else f"{orig_sid}__bal{cnt:03d}"
                selected_indices.append(orig_i)
                balanced_ids.append(new_sid)
                parent_ids.append(orig_sid)

        # Deterministically shuffle balanced rows.
        perm = rng.permutation(len(selected_indices))
        ordered_indices = [selected_indices[int(p)] for p in perm]
        ordered_ids = [balanced_ids[int(p)] for p in perm]
        ordered_parents = [parent_ids[int(p)] for p in perm]

        idx_arr = np.asarray(ordered_indices, dtype=np.int64)
        new_manifest = bundle.manifest_df.iloc[idx_arr].reset_index(drop=True).copy()
        new_manifest["sample_id"] = ordered_ids
        new_manifest["parent_sample_id"] = ordered_parents

        y_dist = bundle.y_distance_km[idx_arr].copy()
        op_classes = [bundle.operating_classes[i] for i in ordered_indices]
        for row_i, op in enumerate(op_classes):
            if op == OperatingClass.HEALTHY.value:
                y_dist[row_i] = np.nan
                if "fault_location_km" in new_manifest.columns:
                    new_manifest.at[row_i, "fault_location_km"] = None
                if "fault_resistance_ohm" in new_manifest.columns:
                    new_manifest.at[row_i, "fault_resistance_ohm"] = None

        balanced_bundle = ManagedDatasetBundle(
            dataset_name=f"{bundle.dataset_name}_balanced",
            sample_ids=ordered_ids,
            y_class=bundle.y_class[idx_arr].copy(),
            y_distance_km=y_dist,
            operating_classes=op_classes,
            sampling_rate_hz=bundle.sampling_rate_hz,
            channel_names=bundle.channel_names,
            manifest_df=new_manifest,
            X_raw=bundle.X_raw[idx_arr].copy() if bundle.X_raw is not None else None,
            X_processed=(
                bundle.X_processed[idx_arr].copy() if bundle.X_processed is not None else None
            ),
            cable_length_km=bundle.cable_length_km,
            dataset_version=bundle.dataset_version,
            generation_config=bundle.generation_config,
        )

        counts_after = balanced_bundle.class_distribution()
        report = BalancingReport(
            split_name=split_name,
            strategy_applied=cfg.strategy,
            balanced=True,
            counts_before=counts_before,
            counts_after=counts_after,
            total_before=total_before,
            total_after=len(balanced_bundle.sample_ids),
        )
        return balanced_bundle, report

    def balance_splits(
        self,
        splits: dict[str, ManagedDatasetBundle],
    ) -> tuple[dict[str, ManagedDatasetBundle], dict[str, BalancingReport]]:
        """Balance eligible splits while guaranteeing the test split remains untouched."""
        out_splits: dict[str, ManagedDatasetBundle] = {}
        reports: dict[str, BalancingReport] = {}

        for split_name, bundle in splits.items():
            if split_name.strip().lower() in {"test", "testing", "holdout"}:
                # Never balance test split; record explicit untouched report.
                dist = bundle.class_distribution()
                out_splits[split_name] = bundle
                reports[split_name] = BalancingReport(
                    split_name=split_name,
                    strategy_applied="none (test_set_protected)",
                    balanced=False,
                    counts_before=dist,
                    counts_after=dist,
                    total_before=len(bundle.sample_ids),
                    total_after=len(bundle.sample_ids),
                )
            else:
                balanced_bundle, rep = self.balance_split(bundle, split_name=split_name)
                out_splits[split_name] = balanced_bundle
                reports[split_name] = rep

        return out_splits, reports


def format_six_class_distribution(bundle: ManagedDatasetBundle) -> dict[str, dict[str, float | int]]:
    """Return formatted counts and percentages across all six operating classes."""
    counts = bundle.class_distribution()
    total = max(1, len(bundle.sample_ids))
    return {
        op.value: {
            "count": counts[op.value],
            "percentage": round((counts[op.value] / total) * 100.0, 2),
        }
        for op in OPERATING_CLASS_ORDER
    }
