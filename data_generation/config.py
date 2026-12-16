"""Development configuration schema and YAML loader for offline dataset generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEV_CONFIG_PATH = Path(__file__).resolve().parent / "generation_config.yaml"


class OfflineDatasetPathsConfig(BaseModel):
    """Output directories and batching controls inside `datasets/`."""

    output_root: str = "datasets"
    dataset_name: str = "underground_cable_fault_11kv"
    dataset_version: str = "v1.0.0"
    samples_per_class: int = Field(ge=1, default=1200)
    random_seed: int = Field(ge=0, default=42)
    batch_shard_size: int = Field(ge=1, le=500, default=100)
    max_retries_per_sample: int = Field(ge=0, le=5, default=2)
    workers: int = Field(ge=0, le=32, default=0)


class OfflineCableConfig(BaseModel):
    """Baseline physical underground cable electrical constants."""

    profile_name: str = "XLPE-11kV-Reference-10km"
    cable_type: Literal["XLPE", "PILC", "EPR"] = "XLPE"
    length_km: float = Field(gt=0.0, default=10.0)
    rated_voltage_kv: float = Field(gt=0.0, default=11.0)
    nominal_frequency_hz: float = Field(gt=0.0, default=50.0)
    resistance_ohm_per_km: float = Field(gt=0.0, default=0.32)
    inductance_mh_per_km: float = Field(gt=0.0, default=0.38)
    capacitance_uf_per_km: float = Field(gt=0.0, default=0.21)
    conductance_s_per_km: float = Field(ge=0.0, default=1.0e-6)
    zero_sequence_factor_r: float = Field(ge=1.0, default=2.5)
    zero_sequence_factor_l: float = Field(ge=1.0, default=2.5)
    zero_sequence_factor_c: float = Field(gt=0.0, le=1.5, default=0.6)


class OfflineSimulationEngineConfig(BaseModel):
    """Electrical transient solver configuration."""

    adapter: Literal["auto", "python", "matlab"] = "auto"
    matlab_model_path: str | None = None
    sampling_rate_hz: float = Field(gt=0.0, default=50000.0)
    duration_sec: float = Field(gt=0.0, default=0.2)
    pre_fault_duration_sec: float = Field(ge=0.0, default=0.04)
    num_pi_sections: int = Field(ge=4, le=200, default=20)
    measurement_end: Literal["sending", "receiving"] = "sending"
    high_r_nonlinear_arc: bool = True


class OfflineSamplingBoundsConfig(BaseModel):
    """Configurable fault parameter bounds, variations, noise, and HIGH_R threshold."""

    fault_location_km_range: tuple[float, float] = (0.1, 9.9)
    endpoint_margin_km: float = Field(gt=0.0, default=0.01)
    standard_resistance_ohm_range: tuple[float, float] = (0.1, 99.9)
    high_r_threshold_ohm: float = Field(gt=0.0, default=100.0)
    high_r_resistance_ohm_range: tuple[float, float] = (100.0, 1000.0)
    ground_resistance_ohm_range: tuple[float, float] = (0.1, 100.0)
    inception_angle_deg_range: tuple[float, float] = (0.0, 360.0)
    load_power_mw_range: tuple[float, float] = (1.0, 10.0)
    load_power_factor_range: tuple[float, float] = (0.80, 0.98)
    source_resistance_ohm_range: tuple[float, float] = (0.25, 1.0)
    source_inductance_mh_range: tuple[float, float] = (2.5, 8.0)
    cable_variation_enabled: bool = True
    cable_param_variation_pct: float = Field(ge=0.0, le=0.5, default=0.05)
    measurement_noise_enabled: bool = True
    snr_db_range: tuple[float, float] = (28.0, 45.0)

    @model_validator(mode="after")
    def validate_ranges(self) -> "OfflineSamplingBoundsConfig":
        if self.standard_resistance_ohm_range[1] > self.high_r_threshold_ohm:
            raise ValueError(
                "standard_resistance_ohm_range upper bound must not exceed high_r_threshold_ohm."
            )
        if self.high_r_resistance_ohm_range[0] < self.high_r_threshold_ohm:
            raise ValueError(
                "high_r_resistance_ohm_range lower bound must be >= high_r_threshold_ohm."
            )
        if self.snr_db_range[0] >= self.snr_db_range[1]:
            raise ValueError("snr_db_range lower bound must be < upper bound.")
        return self


class OfflineValidationConfig(BaseModel):
    """Per-sample and dataset-level physical validation criteria."""

    expected_sampling_rate_hz: float = Field(gt=0.0, default=50000.0)
    expected_sequence_length: int = Field(gt=10, default=10000)
    min_voltage_rms_v: float = Field(ge=0.0, default=100.0)
    max_voltage_abs_v: float = Field(gt=0.0, default=200000.0)
    min_current_rms_a: float = Field(ge=0.0, default=0.1)
    max_current_abs_a: float = Field(gt=0.0, default=500000.0)
    flatline_std_epsilon: float = Field(gt=0.0, default=1.0e-6)


class OfflinePreprocessingConfig(BaseModel):
    """Filtering, windowing, anti-leakage splitting, and train-only normalization config."""

    filter_enabled: bool = True
    filter_type: Literal["lowpass", "highpass", "bandpass", "notch", "none"] = "lowpass"
    cutoff_hz: float = Field(gt=0.0, default=20000.0)
    window_size_samples: int = Field(ge=16, default=2048)
    pre_event_samples: int = Field(ge=0, default=512)
    segmentation_mode: Literal["auto_onset", "inception_aligned", "sliding_window"] = "auto_onset"
    normalization_method: Literal["z_score", "min_max", "robust", "none"] = "z_score"
    train_ratio: float = Field(gt=0.0, lt=1.0, default=0.75)
    validation_ratio: float = Field(gt=0.0, lt=1.0, default=0.15)
    test_ratio: float = Field(gt=0.0, lt=1.0, default=0.10)
    group_by: Literal["scenario", "parameter_cluster", "auto"] = "parameter_cluster"

    @model_validator(mode="after")
    def validate_split_ratios(self) -> "OfflinePreprocessingConfig":
        total = self.train_ratio + self.validation_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}.")
        return self


class OfflineGenerationConfig(BaseModel):
    """Top-level configuration for offline development synthetic dataset generation."""

    dataset: OfflineDatasetPathsConfig = Field(default_factory=OfflineDatasetPathsConfig)
    cable: OfflineCableConfig = Field(default_factory=OfflineCableConfig)
    simulation: OfflineSimulationEngineConfig = Field(default_factory=OfflineSimulationEngineConfig)
    sampling_bounds: OfflineSamplingBoundsConfig = Field(default_factory=OfflineSamplingBoundsConfig)
    validation: OfflineValidationConfig = Field(default_factory=OfflineValidationConfig)
    preprocessing: OfflinePreprocessingConfig = Field(default_factory=OfflinePreprocessingConfig)

    def resolve_output_root(self, project_root: Path | None = None) -> Path:
        root = (project_root or PROJECT_ROOT).resolve()
        candidate = Path(self.dataset.output_root)
        return candidate if candidate.is_absolute() else (root / candidate).resolve()


def load_generation_config(config_path: str | Path | None = None) -> OfflineGenerationConfig:
    """Load and validate offline dataset generation configuration from YAML."""
    target = Path(config_path) if config_path else DEFAULT_DEV_CONFIG_PATH
    if not target.exists():
        return OfflineGenerationConfig()
    with target.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}
    return OfflineGenerationConfig.model_validate(raw)
