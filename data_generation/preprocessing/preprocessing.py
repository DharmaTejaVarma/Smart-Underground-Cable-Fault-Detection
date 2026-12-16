"""Streaming validation, filtering, event segmentation, grouped splitting, and train-only scaling."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_generation.config import OfflineGenerationConfig
from data_generation.simulation_engine.base_engine import CHANNEL_NAMES, OperatingClass
from data_generation.utils.metadata import CLASS_ORDER
from src.dataset.balancer import BalancingConfig, DatasetBalancer
from src.dataset.labeling import CLASS_TO_INDEX
from src.dataset.loader import ManagedDatasetBundle
from src.dataset.splitter import DatasetSplitConfig, DatasetSplitter
from src.dataset.statistics import generate_dataset_report
from src.models.deep_learning.predict import ChannelStandardizer
from src.preprocessing.filtering import DigitalFilter, FilterConfig
from src.preprocessing.segmentation import FaultEventSegmenter, SegmentationConfig


def run_offline_preprocessing_and_split(
    cfg: OfflineGenerationConfig,
    *,
    datasets_root: Path,
) -> dict[str, Any]:
    """Process `datasets/raw/<CLASS>/` shards into grouped `datasets/processed/{train,validation,test}`."""
    raw_root = datasets_root / "raw"
    proc_root = datasets_root / "processed"
    proc_root.mkdir(parents=True, exist_ok=True)

    p_cfg = cfg.preprocessing
    flt = DigitalFilter(
        FilterConfig(
            enabled=p_cfg.filter_enabled,
            filter_type=p_cfg.filter_type,
            cutoff_hz=p_cfg.cutoff_hz,
        )
    )
    segmenter = FaultEventSegmenter(
        SegmentationConfig(
            mode=p_cfg.segmentation_mode,
            window_size_samples=p_cfg.window_size_samples,
            pre_event_samples=min(p_cfg.pre_event_samples, p_cfg.window_size_samples - 1),
            nominal_frequency_hz=cfg.cable.nominal_frequency_hz,
            fallback_event_sample=int(round(cfg.simulation.pre_fault_duration_sec * cfg.simulation.sampling_rate_hz)),
        )
    )

    raw_seg_chunks: list[np.ndarray] = []
    proc_seg_chunks: list[np.ndarray] = []
    meta_chunks: list[pd.DataFrame] = []

    for cls_name in CLASS_ORDER:
        cls_dir = raw_root / cls_name
        shards = sorted(cls_dir.glob("batch_*.npz"))
        meta_path = cls_dir / "class_metadata.csv"
        if not shards or not meta_path.exists():
            continue
        cls_meta = pd.read_csv(meta_path)
        meta_by_id = cls_meta.assign(_sid_idx=cls_meta["sample_id"].astype(str)).set_index("_sid_idx")

        for shard_path in shards:
            with np.load(shard_path, allow_pickle=False) as arc:
                x_batch = np.asarray(arc["X"], dtype=np.float32)
                s_ids = [str(s) for s in arc["sample_ids"].tolist()]
            if len(x_batch) == 0:
                continue

            sub_meta = meta_by_id.loc[s_ids].reset_index(drop=True)

            raw_out = segmenter.segment_batch(
                x_batch,
                sampling_rate_hz=cfg.simulation.sampling_rate_hz,
                manifest_df=sub_meta,
            )
            raw_seg = raw_out.X_segments.astype(np.float32)

            filtered_batch = flt.apply(
                x_batch,
                sampling_rate_hz=cfg.simulation.sampling_rate_hz,
                channel_names=CHANNEL_NAMES,
            )
            filt_seg = np.empty_like(raw_seg)
            for seg_i in range(len(raw_out.source_indices)):
                src_i = int(raw_out.source_indices[seg_i])
                st_i = int(raw_out.start_samples[seg_i])
                en_i = int(raw_out.end_samples[seg_i])
                filt_seg[seg_i] = filtered_batch[src_i, st_i:en_i].astype(np.float32)

            raw_seg_chunks.append(raw_seg)
            proc_seg_chunks.append(filt_seg)
            meta_chunks.append(sub_meta)

    if not meta_chunks:
        raise RuntimeError("No generated raw samples found under datasets/raw/. Run dataset generation first.")

    X_raw_all = np.concatenate(raw_seg_chunks, axis=0)
    X_filtered_all = np.concatenate(proc_seg_chunks, axis=0)
    full_meta = pd.concat(meta_chunks, ignore_index=True)

    sample_ids = full_meta["sample_id"].astype(str).tolist()
    op_classes = full_meta["operating_class"].astype(str).tolist()
    y_class = np.asarray(
        [CLASS_TO_INDEX[OperatingClass(op)] for op in op_classes],
        dtype=np.int64,
    )
    y_dist = pd.to_numeric(full_meta["fault_location_km"], errors="coerce").to_numpy(dtype=np.float32)

    bundle = ManagedDatasetBundle(
        dataset_name=cfg.dataset.dataset_name,
        sample_ids=sample_ids,
        y_class=y_class,
        y_distance_km=y_dist,
        operating_classes=op_classes,
        sampling_rate_hz=cfg.simulation.sampling_rate_hz,
        channel_names=CHANNEL_NAMES,
        manifest_df=full_meta,
        X_raw=X_raw_all,
        X_processed=X_filtered_all,
        cable_length_km=cfg.cable.length_km,
        dataset_version=cfg.dataset.dataset_version,
        generation_config=cfg.model_dump(mode="json"),
    )

    split_cfg = DatasetSplitConfig(
        train_ratio=p_cfg.train_ratio,
        val_ratio=p_cfg.validation_ratio,
        test_ratio=p_cfg.test_ratio,
        group_by=p_cfg.group_by,
        random_seed=cfg.dataset.random_seed,
    )
    split_res = DatasetSplitter(split_cfg).split(bundle)

    # Balance training split ONLY if genuinely imbalanced (>5% class spread); avoid duplicating balanced classes
    train_counts = list(split_res.splits["train"].class_distribution().values())
    if train_counts and min(train_counts) / max(1, max(train_counts)) < 0.90:
        bal_cfg = BalancingConfig(strategy="oversample", random_seed=cfg.dataset.random_seed, apply_to_splits=("train",))
        balanced_splits, bal_reports = DatasetBalancer(bal_cfg).balance_splits(split_res.splits)
    else:
        bal_cfg = BalancingConfig(strategy="none", random_seed=cfg.dataset.random_seed, apply_to_splits=())
        balanced_splits, bal_reports = DatasetBalancer(bal_cfg).balance_splits(split_res.splits)

    # Fit z-score standardizer strictly on train split waveforms; transform train/val/test cleanly
    train_bundle = balanced_splits["train"]
    assert train_bundle.X_processed is not None
    scaler = ChannelStandardizer.fit(train_bundle.X_processed)
    scaler_path = proc_root / "channel_scaler.json"
    scaler.save(scaler_path)

    split_folder_map = {"train": "train", "val": "validation", "test": "test"}
    split_sizes: dict[str, int] = {}
    class_dist_by_split: dict[str, dict[str, int]] = {}
    split_files: dict[str, dict[str, str]] = {}

    for internal_split, folder_name in split_folder_map.items():
        sp_bundle = balanced_splits[internal_split]
        sp_dir = proc_root / folder_name
        sp_dir.mkdir(parents=True, exist_ok=True)

        assert sp_bundle.X_raw is not None and sp_bundle.X_processed is not None
        x_norm = scaler.transform(sp_bundle.X_processed).astype(np.float32)
        sp_bundle.X_processed = x_norm

        np.save(sp_dir / "waveforms_raw.npy", sp_bundle.X_raw.astype(np.float32))
        np.save(sp_dir / "waveforms_processed.npy", x_norm)
        np.save(sp_dir / "labels_class.npy", sp_bundle.y_class.astype(np.int64))
        np.save(sp_dir / "labels_distance_km.npy", sp_bundle.y_distance_km.astype(np.float32))
        np.save(sp_dir / "sample_ids.npy", np.asarray(sp_bundle.sample_ids, dtype="<U64"))

        sp_meta_df = sp_bundle.manifest_df.copy()
        sp_meta_df["split"] = folder_name
        sp_csv = sp_dir / "metadata.csv"
        sp_pq = sp_dir / "metadata.parquet"
        sp_meta_df.to_csv(sp_csv, index=False)
        sp_meta_df.to_parquet(sp_pq, index=False)

        split_sizes[folder_name] = len(sp_bundle.sample_ids)
        class_dist_by_split[folder_name] = sp_bundle.class_distribution()
        split_files[folder_name] = {
            "waveforms_raw_npy": str(sp_dir / "waveforms_raw.npy"),
            "waveforms_processed_npy": str(sp_dir / "waveforms_processed.npy"),
            "metadata_csv": str(sp_csv),
            "metadata_parquet": str(sp_pq),
        }

    # Save version manifest & comprehensive dataset report compatible with existing loader/UI services
    version_manifest = {
        "dataset_name": cfg.dataset.dataset_name,
        "dataset_version": cfg.dataset.dataset_version,
        "random_seed": cfg.dataset.random_seed,
        "split_sizes": {
            "train": split_sizes["train"],
            "val": split_sizes["validation"],
            "test": split_sizes["test"],
        },
        "class_distribution_by_split": class_dist_by_split,
        "leakage_check_passed": split_res.leakage_check_passed,
        "balancing_reports": {k: v.model_dump(mode="json") for k, v in bal_reports.items()},
        "generation_config": {
            "offline_config": cfg.model_dump(mode="json"),
            "split_config": split_cfg.model_dump(mode="json"),
            "balancing_config": bal_cfg.model_dump(mode="json"),
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with (proc_root / "version_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(version_manifest, handle, indent=2)

    report_obj = generate_dataset_report(
        balanced_splits,
        dataset_name=cfg.dataset.dataset_name,
        dataset_version=cfg.dataset.dataset_version,
        leakage_check_passed=split_res.leakage_check_passed,
        balancing_reports=bal_reports,
        generation_config=version_manifest["generation_config"],
        output_path=proc_root / "dataset_report.json",
    )

    return {
        "split_sizes": split_sizes,
        "class_distribution_by_split": class_dist_by_split,
        "leakage_check_passed": split_res.leakage_check_passed,
        "split_manifest_df": split_res.split_manifest_df,
        "scaler_path": str(scaler_path),
        "dataset_report_json": str(proc_root / "dataset_report.json"),
        "version_manifest_json": str(proc_root / "version_manifest.json"),
        "split_files": split_files,
        "total_processed": sum(split_sizes.values()),
        "dataset_report": report_obj.model_dump(mode="json"),
    }
