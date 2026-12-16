"""Reproducible grouped dataset splitting preventing scenario and near-duplicate leakage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator

from src.core.exceptions import DomainValidationError
from src.core.logging import get_logger
from src.dataset.loader import ManagedDatasetBundle
from src.simulation.base import OperatingClass

logger = get_logger("dataset.splitter")


class DatasetSplitConfig(BaseModel):
    """Configuration for reproducible, leakage-free train/val/test splitting."""

    train_ratio: float = Field(gt=0.0, lt=1.0, default=0.70)
    val_ratio: float = Field(gt=0.0, lt=1.0, default=0.15)
    test_ratio: float = Field(gt=0.0, lt=1.0, default=0.15)
    group_by: Literal["scenario", "parameter_cluster", "auto"] = "auto"
    distance_bin_km: float = Field(gt=0.0, default=0.25)
    resistance_log_bin_width: float = Field(gt=0.0, default=0.35)
    healthy_load_bin_mw: float = Field(gt=0.0, default=2.0)
    healthy_angle_bin_deg: float = Field(gt=0.0, default=45.0)
    random_seed: int = Field(ge=0, default=42)

    @model_validator(mode="after")
    def validate_ratios(self) -> DatasetSplitConfig:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0 (got {total:.6f}).")
        return self


@dataclass(slots=True)
class DatasetSplitResult:
    """Disjoint train/val/test ManagedDatasetBundles plus leakage audit metadata."""

    splits: dict[str, ManagedDatasetBundle]
    group_ids_by_split: dict[str, set[str]]
    sample_group_keys: list[str]
    split_manifest_df: pd.DataFrame
    leakage_check_passed: bool


def _base_scenario_id(sample_id: str, manifest_df: pd.DataFrame, row_idx: int) -> str:
    if "parent_sample_id" in manifest_df.columns:
        val = manifest_df["parent_sample_id"].iloc[row_idx]
        if pd.notna(val) and str(val).strip():
            return str(val)
    if "scenario_id" in manifest_df.columns:
        val = manifest_df["scenario_id"].iloc[row_idx]
        if pd.notna(val) and str(val).strip():
            return str(val).split("#")[0]
    return sample_id.split("#")[0]


def compute_group_keys(
    bundle: ManagedDatasetBundle,
    config: DatasetSplitConfig,
) -> list[str]:
    """Compute grouping key per sample to prevent identical or near-identical leakage."""
    df = bundle.manifest_df
    has_dist = "fault_location_km" in df.columns
    has_res = "fault_resistance_ohm" in df.columns
    use_clusters = config.group_by == "parameter_cluster" or (
        config.group_by == "auto" and has_dist and has_res
    )

    if not use_clusters:
        return [_base_scenario_id(sid, df, i) for i, sid in enumerate(bundle.sample_ids)]

    has_subtype = "fault_subtype" in df.columns
    has_load = "load_power_mw" in df.columns
    has_angle = "inception_angle_deg" in df.columns

    keys: list[str] = []
    for i, sid in enumerate(bundle.sample_ids):
        op = bundle.operating_classes[i]
        subtype = str(df["fault_subtype"].iloc[i]) if has_subtype else op

        if op == OperatingClass.HEALTHY.value:
            if has_load or has_angle:
                load_bin = (
                    int(float(df["load_power_mw"].iloc[i]) / config.healthy_load_bin_mw)
                    if (has_load and pd.notna(df["load_power_mw"].iloc[i]))
                    else 0
                )
                ang_bin = (
                    int(float(df["inception_angle_deg"].iloc[i]) / config.healthy_angle_bin_deg)
                    if (has_angle and pd.notna(df["inception_angle_deg"].iloc[i]))
                    else 0
                )
                keys.append(f"HEALTHY|L{load_bin}|A{ang_bin}")
            else:
                keys.append(_base_scenario_id(sid, df, i))
            continue

        dist_val = bundle.y_distance_km[i]
        dist_bin = (
            int(float(dist_val) / config.distance_bin_km)
            if not np.isnan(dist_val)
            else -1
        )
        res_raw = df["fault_resistance_ohm"].iloc[i] if has_res else None
        if res_raw is not None and pd.notna(res_raw) and float(res_raw) > 0.0:
            res_bin = int(np.floor(np.log10(float(res_raw)) / config.resistance_log_bin_width))
        else:
            res_bin = -1

        keys.append(f"{subtype}|D{dist_bin}|R{res_bin}")
    return keys


class DatasetSplitter:
    """Performs reproducible, stratified, group-aware train/val/test dataset splitting."""

    def __init__(self, config: DatasetSplitConfig | None = None) -> None:
        self.config = config or DatasetSplitConfig()

    def split(self, bundle: ManagedDatasetBundle) -> DatasetSplitResult:
        """Split ManagedDatasetBundle into disjoint train, val, and test partitions."""
        n_total = len(bundle.sample_ids)
        if n_total < 3:
            raise DomainValidationError(
                f"At least 3 samples are required for train/val/test splitting (got {n_total})."
            )

        group_keys = compute_group_keys(bundle, self.config)
        groups: dict[str, list[int]] = {}
        for idx, gkey in enumerate(group_keys):
            groups.setdefault(gkey, []).append(idx)

        if len(groups) < 3:
            raise DomainValidationError(
                f"Dataset only produced {len(groups)} distinct scenario/parameter groups; "
                "need at least 3 groups to form disjoint train, val, and test splits."
            )

        # Group by class label (for single-class bundles or multi-class bundles).
        groups_by_class: dict[int, list[str]] = {}
        for gkey in sorted(groups.keys()):
            cls_label = int(bundle.y_class[groups[gkey][0]])
            groups_by_class.setdefault(cls_label, []).append(gkey)

        split_names = ("train", "val", "test")
        ratios = {
            "train": self.config.train_ratio,
            "val": self.config.val_ratio,
            "test": self.config.test_ratio,
        }
        split_indices: dict[str, list[int]] = {s: [] for s in split_names}
        group_ids_by_split: dict[str, set[str]] = {s: set() for s in split_names}

        for cls_label in sorted(groups_by_class.keys()):
            cls_groups = list(groups_by_class[cls_label])
            rng = np.random.default_rng(self.config.random_seed + cls_label)
            perm = rng.permutation(len(cls_groups))
            shuffled_groups = [cls_groups[int(p)] for p in perm]

            cls_total_samples = sum(len(groups[g]) for g in shuffled_groups)
            targets = {s: cls_total_samples * ratios[s] for s in split_names}
            current = {s: 0 for s in split_names}

            # Sort largest groups first after deterministic shuffle for balanced packing.
            # When >= 3 groups exist for this class, seed one group into test, val, train
            # only if target > 0, then greedily assign remaining groups by relative deficit.
            remaining_groups = list(shuffled_groups)
            if len(remaining_groups) >= 3:
                for s in ("test", "val", "train"):
                    chosen_g = remaining_groups.pop(0)
                    split_indices[s].extend(groups[chosen_g])
                    group_ids_by_split[s].add(chosen_g)
                    current[s] += len(groups[chosen_g])

            for gkey in remaining_groups:
                g_size = len(groups[gkey])
                # Choose split with largest positive relative deficit (target - current) / target.
                best_split = max(
                    split_names,
                    key=lambda s: (targets[s] - current[s]) / max(1.0, targets[s]),
                )
                split_indices[best_split].extend(groups[gkey])
                group_ids_by_split[best_split].add(gkey)
                current[best_split] += g_size

        # Guarantee non-empty val and test when overall >= 3 groups exist (e.g., few classes).
        for empty_candidate in ("test", "val"):
            if not split_indices[empty_candidate]:
                donor = max(split_names, key=lambda s: len(group_ids_by_split[s]))
                if len(group_ids_by_split[donor]) > 1:
                    moved_group = sorted(group_ids_by_split[donor])[-1]
                    group_ids_by_split[donor].remove(moved_group)
                    group_ids_by_split[empty_candidate].add(moved_group)
                    moved_set = set(groups[moved_group])
                    split_indices[donor] = [i for i in split_indices[donor] if i not in moved_set]
                    split_indices[empty_candidate].extend(groups[moved_group])

        # Verify zero group leakage and zero sample ID overlap across splits.
        tr_g, va_g, te_g = (
            group_ids_by_split["train"],
            group_ids_by_split["val"],
            group_ids_by_split["test"],
        )
        leakage_ok = tr_g.isdisjoint(va_g) and tr_g.isdisjoint(te_g) and va_g.isdisjoint(te_g)
        if not leakage_ok:  # pragma: no cover
            raise DomainValidationError("Group leakage detected between dataset splits.")

        splits: dict[str, ManagedDatasetBundle] = {}
        manifest_rows: list[dict[str, object]] = []
        for s in split_names:
            sorted_idx = sorted(split_indices[s])
            sub_bundle = bundle.slice_by_indices(sorted_idx, name_suffix=f"_{s}")
            # Preserve null fault parameters for Healthy samples explicitly.
            healthy_mask = sub_bundle.y_class == 0
            if np.any(healthy_mask):
                sub_bundle.y_distance_km[healthy_mask] = np.nan
            splits[s] = sub_bundle

            for local_i, orig_idx in enumerate(sorted_idx):
                dist_val = sub_bundle.y_distance_km[local_i]
                is_healthy = sub_bundle.operating_classes[local_i] == OperatingClass.HEALTHY.value
                res_raw = (
                    sub_bundle.manifest_df["fault_resistance_ohm"].iloc[local_i]
                    if "fault_resistance_ohm" in sub_bundle.manifest_df.columns
                    else None
                )
                fault_res = (
                    None
                    if (is_healthy or res_raw is None or pd.isna(res_raw))
                    else float(res_raw)
                )
                manifest_rows.append(
                    {
                        "sample_id": sub_bundle.sample_ids[local_i],
                        "split": s,
                        "group_id": group_keys[orig_idx],
                        "operating_class": sub_bundle.operating_classes[local_i],
                        "class_index": int(sub_bundle.y_class[local_i]),
                        "fault_location_km": None if (is_healthy or np.isnan(dist_val)) else float(dist_val),
                        "fault_resistance_ohm": fault_res,
                    }
                )

        split_manifest_df = pd.DataFrame(manifest_rows)
        logger.info(
            "Split '%s' (%s grouping): sizes=%s, groups=%s",
            bundle.dataset_name,
            self.config.group_by,
            {k: len(v.sample_ids) for k, v in splits.items()},
            {k: len(v) for k, v in group_ids_by_split.items()},
        )
        return DatasetSplitResult(
            splits=splits,
            group_ids_by_split=group_ids_by_split,
            sample_group_keys=group_keys,
            split_manifest_df=split_manifest_df,
            leakage_check_passed=leakage_ok,
        )
