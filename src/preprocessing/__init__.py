"""Waveform preprocessing and leakage-free normalization pipeline (Phase 5)."""

from src.preprocessing.filtering import DigitalFilter, FilterConfig
from src.preprocessing.normalization import (
    FittedNormalizationParams,
    NormalizationConfig,
    WaveformNormalizer,
)
from src.preprocessing.pipeline import (
    NoiseAugmentationConfig,
    PreprocessingPipeline,
    PreprocessingPipelineConfig,
    PreprocessingPipelineResult,
    SplitConfig,
    SplitProcessedData,
    apply_gaussian_snr_noise,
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

__all__ = [
    "DigitalFilter",
    "FaultEventSegmenter",
    "FilterConfig",
    "FittedNormalizationParams",
    "NoiseAugmentationConfig",
    "NormalizationConfig",
    "PreprocessingPipeline",
    "PreprocessingPipelineConfig",
    "PreprocessingPipelineResult",
    "SegmentationConfig",
    "SegmentationOutput",
    "SplitConfig",
    "SplitProcessedData",
    "WaveletDenoiser",
    "WaveletDenoisingConfig",
    "WaveformNormalizer",
    "apply_gaussian_snr_noise",
    "evaluate_denoising_effect",
]
