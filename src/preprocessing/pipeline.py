"""End-to-end leakage-free waveform preprocessing and validation pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, Field, model_validator
from sklearn.model_selection import train_test_split
from sqlalchemy.orm import Session

from src.core.config import AppSettings, get_settings
from src.core.exceptions import DomainValidationError
from src.core.logging import get_logger
from src.dataset.dataset_schema import (
    DatasetValidationReport,
    LoadedWaveformDataset,
)
from src.dataset.statistics import DatasetStatisticsReport, compute_dataset_statistics
from src.dataset.validator import DatasetValidationConfig, DatasetValidator
from src.db.repositories import CableProfileRepository, DatasetRecordRepository
from src.db.schemas import DatasetRecordCreate
from src.preprocessing.filtering import DigitalFilter, FilterConfig
from src.preprocessing.normalization import (
    NormalizationConfig,
    WaveformNormalizer,
)
from src.preprocessing.segmentation import (
    FaultEventSegmenter,
    SegmentationConfig,
    SegmentationOutput,
)
from src.preprocessing.wavelet_denoising import (
    WaveletDenoiser,
    WaveletDenoisingConfig,
    evaluate_denoising_effect,
)

if TYPE_CHECKING:
    pass

logger = get_logger("preprocessing.pipeline")


class NoiseAugmentationConfig(BaseModel):
    """Configurable additive white Gaussian noise calibrated to signal SNR (dB)."""

    enabled: bool = False
    snr_db_range: tuple[float, float] = (25.0, 40.0)
    seed: int = Field(ge=0, default=42)
    apply_to_splits: tuple[Literal["train", "val", "test"], ...] = ("train",)

    @model_validator(mode="after")
    def validate_snr_bounds(self) -> NoiseAugmentationConfig:
        low, high = self.snr_db_range
        if low >= high:
            raise ValueError("snr_db_range lower bound must be strictly less than upper bound.")
        return self


class SplitConfig(BaseModel):
    """Stratified train/val/test split configuration."""

    train_ratio: float = Field(gt=0.0, lt=1.0, default=0.70)
    val_ratio: float = Field(gt=0.0, lt=1.0, default=0.15)
    test_ratio: float = Field(gt=0.0, lt=1.0, default=0.15)
    stratify: bool = True
    random_seed: int = Field(ge=0, default=42)

    @model_validator(mode="after")
    def validate_ratios(self) -> SplitConfig:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0 (got {total:.6f}).")
        return self


class PreprocessingPipelineConfig(BaseModel):
    """Unified configuration for validation, splitting, filtering, denoising, segmentation, and scaling."""

    validation: DatasetValidationConfig = Field(default_factory=DatasetValidationConfig)
    splitting: SplitConfig = Field(default_factory=SplitConfig)
    noise_augmentation: NoiseAugmentationConfig = Field(default_factory=NoiseAugmentationConfig)
    filtering: FilterConfig = Field(default_factory=FilterConfig)
    denoising: WaveletDenoisingConfig = Field(default_factory=WaveletDenoisingConfig)
    segmentation: SegmentationConfig = Field(default_factory=SegmentationConfig)
    normalization: NormalizationConfig = Field(default_factory=NormalizationConfig)

    @classmethod
    def from_app_settings(
        cls,
        settings: AppSettings,
        *,
        enable_denoising: bool = False,
        enable_noise_augmentation: bool = False,
    ) -> PreprocessingPipelineConfig:
        """Build PreprocessingPipelineConfig initialized from config.yaml settings."""
        return cls(
            validation=DatasetValidationConfig(
                expected_num_channels=settings.model.input_channels,
                expected_sampling_rate_hz=settings.simulation.sampling_rate_hz,
            ),
            splitting=SplitConfig(
                train_ratio=settings.dataset.train_ratio,
                val_ratio=settings.dataset.val_ratio,
                test_ratio=settings.dataset.test_ratio,
                random_seed=settings.simulation.random_seed,
            ),
            noise_augmentation=NoiseAugmentationConfig(
                enabled=enable_noise_augmentation,
                snr_db_range=settings.simulation.snr_db_range,
                seed=settings.simulation.random_seed,
            ),
            filtering=FilterConfig(
                enabled=True,
                filter_type="lowpass",
                order=4,
                cutoff_hz=min(15000.0, 0.4 * settings.simulation.sampling_rate_hz),
            ),
            denoising=WaveletDenoisingConfig(enabled=enable_denoising),
            segmentation=SegmentationConfig(
                mode="auto_onset",
                window_size_samples=settings.dataset.window_size_samples,
                stride_samples=settings.dataset.stride_samples,
                nominal_frequency_hz=settings.cable.nominal_frequency_hz,
                fallback_event_sample=int(
                    round(settings.simulation.pre_fault_duration_sec * settings.simulation.sampling_rate_hz)
                ),
            ),
            normalization=NormalizationConfig(
                method=settings.dataset.normalization_method,
                scope="per_channel",
            ),
        )


def apply_gaussian_snr_noise(
    waveforms: np.ndarray,
    *,
    snr_db_range: tuple[float, float],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Add calibrated Gaussian noise per sample and channel matching sampled SNR (dB)."""
    if waveforms.ndim != 3:
        raise DomainValidationError(
            f"Expected 3D waveform tensor (N, T, C), got shape {list(waveforms.shape)}."
        )
    out = np.array(waveforms, dtype=np.float64, copy=True)
    n_samples, seq_len, n_ch = out.shape
    sampled_snrs = rng.uniform(snr_db_range[0], snr_db_range[1], size=(n_samples,))

    for i in range(n_samples):
        snr_linear = 10.0 ** (sampled_snrs[i] / 10.0)
        for c in range(n_ch):
            sig_power = float(np.mean(np.square(out[i, :, c])))
            if sig_power > 0.0:
                noise_std = float(np.sqrt(sig_power / snr_linear))
                out[i, :, c] += rng.normal(0.0, noise_std, size=seq_len)

    return out, sampled_snrs


@dataclass(slots=True)
class SplitProcessedData:
    """Processed split arrays alongside preserved raw segments and linked sample IDs."""

    split_name: str
    sample_ids: list[str]
    parent_sample_ids: list[str]
    X_processed: np.ndarray  # normalized processed segments (M, W, 6)
    X_unnormalized: np.ndarray  # filtered/denoised segments before normalization (M, W, 6)
    X_raw_segments: np.ndarray  # untouched raw waveform segments (M, W, 6)
    y_class: np.ndarray
    y_distance_km: np.ndarray
    operating_classes: list[str]
    start_samples: np.ndarray
    end_samples: np.ndarray
    detected_event_samples: np.ndarray


@dataclass(slots=True)
class PreprocessingPipelineResult:
    """Complete output bundle produced by PreprocessingPipeline.run()."""

    raw_dataset: LoadedWaveformDataset
    validation_report: DatasetValidationReport
    statistics_report: DatasetStatisticsReport
    normalizer: WaveformNormalizer
    splits: dict[str, SplitProcessedData]
    denoising_evaluation: dict[str, Any] | None
    saved_paths: dict[str, Any]


def _split_indices(
    y_class: np.ndarray,
    cfg: SplitConfig,
) -> dict[str, np.ndarray]:
    """Split sample indices into disjoint train, val, and test partitions."""
    n = len(y_class)
    if n < 3:
        raise DomainValidationError(
            f"At least 3 valid samples are required to create train/val/test splits (got {n})."
        )

    indices = np.arange(n, dtype=np.int64)
    val_test_ratio = cfg.val_ratio + cfg.test_ratio
    unique_classes, counts = np.unique(y_class, return_counts=True)
    can_stratify_first = (
        cfg.stratify
        and len(unique_classes) > 1
        and int(np.min(counts)) >= 2
        and int(round(n * val_test_ratio)) >= len(unique_classes)
        and int(round(n * cfg.train_ratio)) >= len(unique_classes)
    )

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=val_test_ratio,
        random_state=cfg.random_seed,
        stratify=y_class if can_stratify_first else None,
    )

    if len(temp_idx) < 2:
        # Ensure non-empty val and test when total samples is very small (e.g., 3).
        val_idx = temp_idx[:1]
        test_idx = train_idx[-1:]
        train_idx = train_idx[:-1]
        return {"train": train_idx, "val": val_idx, "test": test_idx}

    temp_y = y_class[temp_idx]
    rel_test = cfg.test_ratio / val_test_ratio
    t_unique, t_counts = np.unique(temp_y, return_counts=True)
    can_stratify_second = (
        cfg.stratify
        and len(t_unique) > 1
        and int(np.min(t_counts)) >= 2
        and int(round(len(temp_idx) * rel_test)) >= len(t_unique)
        and int(round(len(temp_idx) * (1.0 - rel_test))) >= len(t_unique)
    )

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=rel_test,
        random_state=cfg.random_seed + 1,
        stratify=temp_y if can_stratify_second else None,
    )
    return {"train": train_idx, "val": val_idx, "test": test_idx}


class PreprocessingPipeline:
    """Validates, splits, preprocesses, normalizes (train-only), and persists waveform datasets."""

    def __init__(
        self,
        config: PreprocessingPipelineConfig | None = None,
        *,
        settings: AppSettings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.config = config or PreprocessingPipelineConfig.from_app_settings(self.settings)

    def _transform_split(
        self,
        split_name: str,
        split_ds: LoadedWaveformDataset,
        *,
        noise_rng: np.random.Generator,
        digital_filter: DigitalFilter,
        denoiser: WaveletDenoiser,
        segmenter: FaultEventSegmenter,
    ) -> tuple[SplitProcessedData, dict[str, Any] | None]:
        """Apply split-level noise, filtering, optional denoising, and segmentation without mutating raw."""
        raw_full = split_ds.X_raw.copy()
        signal_work = raw_full.copy()

        # 1. Optional SNR noise augmentation
        if (
            self.config.noise_augmentation.enabled
            and split_name in self.config.noise_augmentation.apply_to_splits
        ):
            signal_work, _snrs = apply_gaussian_snr_noise(
                signal_work,
                snr_db_range=self.config.noise_augmentation.snr_db_range,
                rng=noise_rng,
            )

        # 2. Digital filtering
        signal_work = digital_filter.apply(
            signal_work,
            sampling_rate_hz=split_ds.sampling_rate_hz,
            channel_names=split_ds.channel_names,
        )

        # 3. Optional wavelet denoising (evaluated against pre-denoised signal)
        denoising_eval: dict[str, Any] | None = None
        if self.config.denoising.enabled:
            before_denoise = signal_work.copy()
            signal_work = denoiser.apply(signal_work)
            denoising_eval = evaluate_denoising_effect(
                before_denoise, signal_work, channel_names=split_ds.channel_names
            )

        # 4. Fault-event segmentation on both processed and preserved raw signals
        seg_proc: SegmentationOutput = segmenter.segment_batch(
            signal_work,
            sampling_rate_hz=split_ds.sampling_rate_hz,
            manifest_df=split_ds.manifest_df,
        )

        # Extract exact matching time windows from untouched raw_full for side-by-side comparison.
        n_seg = seg_proc.X_segments.shape[0]
        raw_segments = np.empty_like(seg_proc.X_segments)
        seg_sample_ids: list[str] = []
        parent_ids: list[str] = []
        seg_classes: list[int] = []
        seg_distances: list[float] = []
        seg_ops: list[str] = []

        is_sliding = self.config.segmentation.mode == "sliding_window"
        for k in range(n_seg):
            src_i = int(seg_proc.source_indices[k])
            st = int(seg_proc.start_samples[k])
            en = int(seg_proc.end_samples[k])
            raw_segments[k] = raw_full[src_i, st:en]
            parent_sid = split_ds.sample_ids[src_i]
            parent_ids.append(parent_sid)
            seg_sample_ids.append(f"{parent_sid}#w{k}" if is_sliding else parent_sid)
            seg_classes.append(int(split_ds.y_class[src_i]))
            seg_distances.append(float(split_ds.y_distance_km[src_i]))
            seg_ops.append(split_ds.operating_classes[src_i])

        split_data = SplitProcessedData(
            split_name=split_name,
            sample_ids=seg_sample_ids,
            parent_sample_ids=parent_ids,
            X_processed=seg_proc.X_segments.copy(),  # normalized later
            X_unnormalized=seg_proc.X_segments,
            X_raw_segments=raw_segments,
            y_class=np.asarray(seg_classes, dtype=np.int64),
            y_distance_km=np.asarray(seg_distances, dtype=np.float64),
            operating_classes=seg_ops,
            start_samples=seg_proc.start_samples,
            end_samples=seg_proc.end_samples,
            detected_event_samples=seg_proc.detected_event_samples,
        )
        return split_data, denoising_eval

    def run(
        self,
        dataset: LoadedWaveformDataset,
        *,
        output_dir: Path | None = None,
        db_session: Session | None = None,
    ) -> PreprocessingPipelineResult:
        """Execute full validation, splitting, preprocessing, train-only normalization, and export."""
        base_dir = output_dir or (
            self.settings.resolve_path(self.settings.dataset.processed_dir)
            / dataset.dataset_name
        )
        raw_dir = base_dir / "raw"
        proc_dir = base_dir / "processed"
        reports_dir = base_dir / "reports"
        for folder in (raw_dir, proc_dir, reports_dir):
            folder.mkdir(parents=True, exist_ok=True)

        # 1. Validate dataset & quarantine corrupted/invalid samples
        validator = DatasetValidator(self.config.validation)
        validation_report_path = reports_dir / "validation_report.json"
        clean_ds, validation_report = validator.validate_dataset(
            dataset, report_output_path=validation_report_path
        )
        if validation_report.valid_count == 0:
            raise DomainValidationError(
                "Zero valid samples remained after dataset validation; preprocessing aborted.",
                details={"validation_report_path": str(validation_report_path)},
            )

        # 2. Preserve original untouched raw waveforms separately
        raw_npz_path = raw_dir / "raw_dataset.npz"
        np.savez_compressed(
            raw_npz_path,
            X_raw=clean_ds.X_raw.astype(np.float32),
            y_class=clean_ds.y_class,
            y_distance_km=clean_ds.y_distance_km.astype(np.float32),
            scenario_ids=np.asarray(clean_ds.sample_ids),
            channel_names=np.asarray(clean_ds.channel_names),
        )
        raw_manifest_path = raw_dir / "raw_manifest.csv"
        clean_ds.manifest_df.to_csv(raw_manifest_path, index=False)

        # 3. Split sample indices BEFORE noise augmentation or normalization fitting
        split_indices = _split_indices(clean_ds.y_class, self.config.splitting)
        noise_rng = np.random.default_rng(self.config.noise_augmentation.seed)
        digital_filter = DigitalFilter(self.config.filtering)
        denoiser = WaveletDenoiser(self.config.denoising)
        segmenter = FaultEventSegmenter(self.config.segmentation)

        splits: dict[str, SplitProcessedData] = {}
        denoising_evaluations: dict[str, Any] = {}
        for split_name in ("train", "val", "test"):
            sub_ds = clean_ds.slice_by_indices(
                split_indices[split_name], name_suffix=f"_{split_name}"
            )
            split_data, den_eval = self._transform_split(
                split_name,
                sub_ds,
                noise_rng=noise_rng,
                digital_filter=digital_filter,
                denoiser=denoiser,
                segmenter=segmenter,
            )
            splits[split_name] = split_data
            if den_eval is not None:
                denoising_evaluations[split_name] = den_eval

        # 4. Fit normalizer STRICTLY ON TRAIN SPLIT ONLY, then transform train/val/test
        normalizer = WaveformNormalizer(self.config.normalization)
        normalizer.fit(
            splits["train"].X_unnormalized,
            split_name="train",
            channel_names=clean_ds.channel_names,
        )
        for split_name, split_data in splits.items():
            split_data.X_processed = normalizer.transform(split_data.X_unnormalized)

        norm_params_path = proc_dir / "normalization_params.json"
        normalizer.save(norm_params_path)

        # Save pipeline configuration
        pipeline_cfg_path = proc_dir / "pipeline_config.yaml"
        with pipeline_cfg_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(self.config.model_dump(mode="json"), handle, sort_keys=False)

        # 5. Save processed splits separately (including raw segment counterparts for evaluation)
        split_npz_paths: dict[str, str] = {}
        manifest_rows: list[dict[str, Any]] = []
        for split_name, split_data in splits.items():
            split_npz = proc_dir / f"{split_name}.npz"
            np.savez_compressed(
                split_npz,
                X=split_data.X_processed.astype(np.float32),
                X_unnormalized=split_data.X_unnormalized.astype(np.float32),
                X_raw_segment=split_data.X_raw_segments.astype(np.float32),
                y_class=split_data.y_class,
                y_distance_km=split_data.y_distance_km.astype(np.float32),
                sample_ids=np.asarray(split_data.sample_ids),
                parent_sample_ids=np.asarray(split_data.parent_sample_ids),
                start_samples=split_data.start_samples,
                end_samples=split_data.end_samples,
                detected_event_samples=split_data.detected_event_samples,
                channel_names=np.asarray(clean_ds.channel_names),
            )
            split_npz_paths[split_name] = str(split_npz)

            for i, sid in enumerate(split_data.sample_ids):
                dist = split_data.y_distance_km[i]
                manifest_rows.append(
                    {
                        "sample_id": sid,
                        "parent_sample_id": split_data.parent_sample_ids[i],
                        "split": split_name,
                        "operating_class": split_data.operating_classes[i],
                        "class_index": int(split_data.y_class[i]),
                        "fault_location_km": None if np.isnan(dist) else float(dist),
                        "segment_start_sample": int(split_data.start_samples[i]),
                        "segment_end_sample": int(split_data.end_samples[i]),
                        "detected_event_sample": int(split_data.detected_event_samples[i]),
                    }
                )

        split_manifest_path = reports_dir / "split_manifest.csv"
        pd.DataFrame(manifest_rows).to_csv(split_manifest_path, index=False)

        # 6. Compute statistics comparing raw segments vs un-normalized filtered/denoised segments
        # Build an aligned LoadedWaveformDataset matching the concatenated split order
        # (also supports sliding_window expansion where M >= N).
        all_raw_segs = np.concatenate(
            [splits[s].X_raw_segments for s in ("train", "val", "test")], axis=0
        )
        all_proc_unnorm = np.concatenate(
            [splits[s].X_unnormalized for s in ("train", "val", "test")], axis=0
        )
        aligned_manifest_df = pd.DataFrame(manifest_rows)
        aligned_stats_ds = LoadedWaveformDataset(
            dataset_name=clean_ds.dataset_name,
            sample_ids=[sid for s in ("train", "val", "test") for sid in splits[s].sample_ids],
            X_raw=all_raw_segs,
            y_class=np.concatenate([splits[s].y_class for s in ("train", "val", "test")], axis=0),
            y_distance_km=np.concatenate(
                [splits[s].y_distance_km for s in ("train", "val", "test")], axis=0
            ),
            operating_classes=[
                op for s in ("train", "val", "test") for op in splits[s].operating_classes
            ],
            sampling_rate_hz=clean_ds.sampling_rate_hz,
            channel_names=clean_ds.channel_names,
            manifest_df=aligned_manifest_df,
            cable_length_km=clean_ds.cable_length_km,
        )
        stats_report_path = reports_dir / "statistics_report.json"
        stats_report = compute_dataset_statistics(
            aligned_stats_ds,
            processed_waveforms=all_proc_unnorm,
            raw_reference_waveforms=all_raw_segs,
            output_path=stats_report_path,
        )

        denoising_eval_path: Path | None = None
        if denoising_evaluations:
            denoising_eval_path = reports_dir / "denoising_evaluation.json"
            with denoising_eval_path.open("w", encoding="utf-8") as handle:
                json.dump(denoising_evaluations, handle, indent=2)

        saved_paths: dict[str, Any] = {
            "output_dir": str(base_dir),
            "raw_dataset_npz": str(raw_npz_path),
            "raw_manifest_csv": str(raw_manifest_path),
            "processed_splits": split_npz_paths,
            "normalization_params_json": str(norm_params_path),
            "pipeline_config_yaml": str(pipeline_cfg_path),
            "validation_report_json": str(validation_report_path),
            "statistics_report_json": str(stats_report_path),
            "split_manifest_csv": str(split_manifest_path),
            "denoising_evaluation_json": (
                str(denoising_eval_path) if denoising_eval_path is not None else None
            ),
        }

        if db_session is not None:
            active_profiles = CableProfileRepository(db_session).list_active()
            if active_profiles:
                ds_repo = DatasetRecordRepository(db_session)
                for split_name, split_data in splits.items():
                    rec_name = f"{clean_ds.dataset_name}_{split_name}"
                    if ds_repo.get_by_name(rec_name) is None:
                        cls_counts: dict[str, int] = {}
                        for op in split_data.operating_classes:
                            cls_counts[op] = cls_counts.get(op, 0) + 1
                        ds_repo.create_from_schema(
                            DatasetRecordCreate(
                                name=rec_name,
                                cable_profile_id=active_profiles[0].id,
                                split_type=split_name.upper(),  # type: ignore[arg-type]
                                file_path=split_npz_paths[split_name],
                                file_format="npz",
                                num_samples=len(split_data.sample_ids),
                                feature_dim=len(clean_ds.channel_names),
                                class_distribution_json=cls_counts,
                                metadata_json={
                                    "raw_dataset_npz": str(raw_npz_path),
                                    "normalization_params_json": str(norm_params_path),
                                    "shape": list(split_data.X_processed.shape),
                                },
                            )
                        )
                saved_paths["registered_in_sqlite"] = True

        logger.info(
            "Preprocessing completed for '%s': valid=%d, rejected=%d, splits=%s",
            clean_ds.dataset_name,
            validation_report.valid_count,
            validation_report.rejected_count,
            {k: len(v.sample_ids) for k, v in splits.items()},
        )
        return PreprocessingPipelineResult(
            raw_dataset=clean_ds,
            validation_report=validation_report,
            statistics_report=stats_report,
            normalizer=normalizer,
            splits=splits,
            denoising_evaluation=denoising_evaluations or None,
            saved_paths=saved_paths,
        )
