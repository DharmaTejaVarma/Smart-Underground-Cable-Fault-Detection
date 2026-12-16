"""Application configuration loader combining config.yaml and environment overrides."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.core.exceptions import ConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


def _validate_range_pair(pair: tuple[float, float], label: str) -> tuple[float, float]:
    low, high = pair
    if low >= high:
        raise ValueError(f"{label} lower bound ({low}) must be less than upper bound ({high}).")
    return pair


class ProjectConfig(BaseModel):
    """High-level project metadata."""

    name: str = Field(min_length=1)
    full_title: str = Field(min_length=1)
    version: str = Field(min_length=1)
    phase: str = Field(min_length=1)
    environment: Literal["development", "staging", "production", "test"] = "development"


class CableConfig(BaseModel):
    """Physical and electrical underground cable parameters."""

    default_profile_name: str = Field(min_length=1)
    cable_type: Literal["XLPE", "PILC", "EPR"] = "XLPE"
    rated_voltage_kv: float = Field(gt=0)
    nominal_frequency_hz: float = Field(gt=0)
    length_km: float = Field(gt=0)
    conductor_material: Literal["copper", "aluminum"] = "copper"
    cross_section_mm2: float = Field(gt=0)
    resistance_ohm_per_km: float = Field(gt=0)
    inductance_mh_per_km: float = Field(gt=0)
    capacitance_uf_per_km: float = Field(gt=0)
    conductance_s_per_km: float = Field(ge=0)
    propagation_velocity_m_per_us: float = Field(gt=0)
    soil_resistivity_ohm_m: float = Field(gt=0)
    burial_depth_m: float = Field(gt=0)
    zero_sequence_factor_r: float = Field(ge=1.0, default=2.5)
    zero_sequence_factor_l: float = Field(ge=1.0, default=2.5)
    zero_sequence_factor_c: float = Field(gt=0.0, le=1.5, default=0.6)


class SimulationConfig(BaseModel):
    """Transient simulation parameters for Phase 2 electrical cable simulation."""

    adapter: Literal["auto", "python", "matlab"] = "auto"
    sampling_rate_hz: float = Field(gt=0)
    duration_sec: float = Field(gt=0)
    pre_fault_duration_sec: float = Field(ge=0)
    num_pi_sections: int = Field(ge=4, le=200, default=20)
    measurement_end: Literal["sending", "receiving"] = "sending"
    source_resistance_ohm: float = Field(gt=0, default=0.5)
    source_inductance_mh: float = Field(ge=0, default=5.0)
    load_power_mw: float = Field(gt=0, default=5.0)
    load_power_factor: float = Field(gt=0.1, le=1.0, default=0.90)
    fault_types: list[str] = Field(min_length=1)
    fault_resistance_ohm_range: tuple[float, float]
    high_r_resistance_ohm_range: tuple[float, float] = (100.0, 1000.0)
    fault_location_km_range: tuple[float, float]
    inception_angle_deg_range: tuple[float, float]
    snr_db_range: tuple[float, float]
    random_seed: int = Field(ge=0)
    matlab_model_path: str | None = None
    artifacts_dir: str = "data/artifacts/simulations"

    @model_validator(mode="after")
    def validate_simulation_bounds(self) -> SimulationConfig:
        if self.pre_fault_duration_sec >= self.duration_sec:
            raise ValueError("pre_fault_duration_sec must be strictly less than duration_sec.")
        _validate_range_pair(self.fault_resistance_ohm_range, "fault_resistance_ohm_range")
        _validate_range_pair(self.high_r_resistance_ohm_range, "high_r_resistance_ohm_range")
        _validate_range_pair(self.fault_location_km_range, "fault_location_km_range")
        _validate_range_pair(self.inception_angle_deg_range, "inception_angle_deg_range")
        _validate_range_pair(self.snr_db_range, "snr_db_range")
        return self


class DatasetConfig(BaseModel):
    """Dataset storage paths, scenario sampling defaults, splitting, and preprocessing settings."""

    raw_dir: str = "data/raw"
    synthetic_dir: str = "data/synthetic"
    scenarios_dir: str = "data/synthetic/scenarios"
    processed_dir: str = "data/processed"
    artifacts_dir: str = "data/artifacts"
    total_samples: int = Field(gt=0)
    train_ratio: float = Field(gt=0, lt=1)
    val_ratio: float = Field(gt=0, lt=1)
    test_ratio: float = Field(gt=0, lt=1)
    file_format: Literal["parquet", "csv", "npz"] = "parquet"
    normalization_method: Literal["z_score", "min_max", "robust", "none"] = "z_score"
    window_size_samples: int = Field(gt=0)
    stride_samples: int = Field(gt=0)
    stratify_by: str = Field(min_length=1)
    load_power_mw_range: tuple[float, float] = (1.0, 10.0)
    load_power_factor_range: tuple[float, float] = (0.80, 0.98)
    resistance_sampling: Literal["uniform", "log_uniform"] = "log_uniform"
    cable_variation_pct: float = Field(ge=0.0, le=0.5, default=0.05)

    @model_validator(mode="after")
    def validate_split_ratios(self) -> DatasetConfig:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"train_ratio + val_ratio + test_ratio must equal 1.0 (got {total:.6f})."
            )
        _validate_range_pair(self.load_power_mw_range, "load_power_mw_range")
        _validate_range_pair(self.load_power_factor_range, "load_power_factor_range")
        if self.load_power_mw_range[0] <= 0.0:
            raise ValueError("load_power_mw_range lower bound must be > 0.")
        if not (0.1 <= self.load_power_factor_range[0] and self.load_power_factor_range[1] <= 1.0):
            raise ValueError("load_power_factor_range must lie within [0.1, 1.0].")
        return self


class ModelConfig(BaseModel):
    """Deep learning model architecture and training hyperparameters."""

    architecture: str = Field(min_length=1)
    framework: Literal["pytorch"] = "pytorch"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    input_layout: Literal["btc", "bct"] = "btc"
    input_channels: int = Field(gt=0)
    sequence_length: int = Field(gt=0)
    num_fault_classes: int = Field(gt=1)
    tasks: list[str] = Field(min_length=1)
    hidden_dim: int = Field(gt=0)
    cnn_channels: list[int] = Field(default_factory=lambda: [32, 64, 128], min_length=2)
    cnn_kernel_sizes: list[int] = Field(default_factory=lambda: [7, 5, 3], min_length=2)
    cnn_pool_size: int = Field(default=2, ge=1)
    bilstm_hidden_dim: int = Field(default=64, gt=0)
    bilstm_num_layers: int = Field(default=2, ge=1)
    se_reduction_ratio: int = Field(default=8, ge=1)
    fusion_dim: int = Field(default=128, gt=0)
    head_hidden_dim: int = Field(default=64, gt=0)
    dropout_rate: float = Field(ge=0.0, lt=1.0)
    batch_size: int = Field(gt=0)
    epochs: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    early_stopping_patience: int = Field(gt=0)
    classification_loss_weight: float = Field(gt=0)
    localization_loss_weight: float = Field(gt=0)
    high_r_loss_weight: float = Field(default=0.5, ge=0.0)
    health_loss_weight: float = Field(default=0.5, ge=0.0)
    distance_loss_type: Literal["smooth_l1", "mse"] = "smooth_l1"
    checkpoint_dir: str = "data/artifacts/checkpoints"
    experiments_dir: str = "experiments/results"

    @model_validator(mode="after")
    def validate_architecture_dimensions(self) -> "ModelConfig":
        """Ensure CNN channel and kernel lists have equal lengths and positive sizes."""
        if len(self.cnn_channels) != len(self.cnn_kernel_sizes):
            raise ValueError("cnn_channels and cnn_kernel_sizes must have the same length.")
        if any(c <= 0 for c in self.cnn_channels):
            raise ValueError("All cnn_channels entries must be positive.")
        if any(k < 1 or k % 2 == 0 for k in self.cnn_kernel_sizes):
            raise ValueError("All cnn_kernel_sizes entries must be positive odd integers.")
        return self


class DatabaseConfig(BaseModel):
    """SQLite database configuration."""

    url: str = "sqlite:///./database/cable_fault.db"
    echo: bool = False
    pool_pre_ping: bool = True
    enable_wal_mode: bool = True

    @field_validator("url")
    @classmethod
    def validate_database_url(cls, value: str) -> str:
        if not value.startswith("sqlite"):
            raise ValueError("Phase 1 database configuration requires a SQLite URL.")
        return value


class LoggingConfig(BaseModel):
    """Logging configuration."""

    level: str = "INFO"
    format: Literal["structured", "json"] = "structured"
    log_dir: str = "logs"
    log_file: str = "app.log"
    max_bytes: int = Field(gt=0)
    backup_count: int = Field(ge=1)

    @field_validator("level")
    @classmethod
    def validate_level(cls, value: str) -> str:
        normalized = value.upper()
        if normalized not in VALID_LOG_LEVELS:
            raise ValueError(f"Unsupported log level '{value}'. Choose from {sorted(VALID_LOG_LEVELS)}.")
        return normalized


class ApiConfig(BaseModel):
    """FastAPI server settings."""

    title: str = "Smart Underground Cable Fault Detection API"
    host: str = "127.0.0.1"
    port: int = Field(ge=1, le=65535)
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:8501"])


class UiConfig(BaseModel):
    """Streamlit UI settings."""

    page_title: str = "Smart Underground Cable Fault Detection"
    api_base_url: str = "http://127.0.0.1:8000"
    refresh_interval_sec: int = Field(ge=5)


class EnvOverrides(BaseSettings):
    """Environment variable overrides loaded from .env and OS environment."""

    model_config = SettingsConfigDict(
        env_file=str(DEFAULT_ENV_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_ENV: Literal["development", "staging", "production", "test"] | None = None
    APP_DEBUG: bool = False
    CONFIG_PATH: str | None = None
    DATABASE_URL: str | None = None
    DATABASE_ECHO: bool | None = None
    LOG_LEVEL: str | None = None
    LOG_FORMAT: Literal["structured", "json"] | None = None
    LOG_DIR: str | None = None
    API_HOST: str | None = None
    API_PORT: int | None = None
    API_BASE_URL: str | None = None
    TORCH_DEVICE: Literal["auto", "cpu", "cuda"] | None = None
    RANDOM_SEED: int | None = None


class AppSettings(BaseModel):
    """Unified, validated application configuration."""

    project: ProjectConfig
    cable: CableConfig
    simulation: SimulationConfig
    dataset: DatasetConfig
    model: ModelConfig
    database: DatabaseConfig
    logging: LoggingConfig
    api: ApiConfig
    ui: UiConfig
    debug: bool = False
    project_root: Path = PROJECT_ROOT
    config_path: Path = DEFAULT_CONFIG_PATH

    @model_validator(mode="after")
    def validate_cross_section_consistency(self) -> AppSettings:
        if self.simulation.fault_location_km_range[1] > self.cable.length_km:
            raise ValueError(
                "simulation.fault_location_km_range upper bound cannot exceed cable.length_km."
            )
        if len(self.simulation.fault_types) != self.model.num_fault_classes:
            raise ValueError(
                "model.num_fault_classes must match len(simulation.fault_types) "
                f"({self.model.num_fault_classes} != {len(self.simulation.fault_types)})."
            )
        return self

    def resolve_path(self, path_value: str | Path) -> Path:
        """Resolve a relative path against project_root."""
        candidate = Path(path_value)
        if candidate.is_absolute():
            return candidate
        return (self.project_root / candidate).resolve()

    def resolved_database_url(self) -> str:
        """Normalize relative SQLite file URLs so they resolve from project_root."""
        url = self.database.url
        if url == "sqlite:///:memory:" or not url.startswith("sqlite:///"):
            return url
        raw_path = url.removeprefix("sqlite:///")
        if raw_path.startswith("./") or not Path(raw_path).is_absolute():
            resolved = (self.project_root / raw_path).resolve()
            return f"sqlite:///{resolved.as_posix()}"
        return url


def _apply_env_overrides(raw_config: dict[str, Any], env: EnvOverrides) -> dict[str, Any]:
    """Merge environment variable overrides onto parsed YAML configuration."""
    updated = {section: dict(values) if isinstance(values, dict) else values for section, values in raw_config.items()}

    if env.APP_ENV is not None:
        updated.setdefault("project", {})["environment"] = env.APP_ENV
    if env.DATABASE_URL is not None:
        updated.setdefault("database", {})["url"] = env.DATABASE_URL
    if env.DATABASE_ECHO is not None:
        updated.setdefault("database", {})["echo"] = env.DATABASE_ECHO
    if env.LOG_LEVEL is not None:
        updated.setdefault("logging", {})["level"] = env.LOG_LEVEL
    if env.LOG_FORMAT is not None:
        updated.setdefault("logging", {})["format"] = env.LOG_FORMAT
    if env.LOG_DIR is not None:
        updated.setdefault("logging", {})["log_dir"] = env.LOG_DIR
    if env.API_HOST is not None:
        updated.setdefault("api", {})["host"] = env.API_HOST
    if env.API_PORT is not None:
        updated.setdefault("api", {})["port"] = env.API_PORT
    if env.API_BASE_URL is not None:
        updated.setdefault("ui", {})["api_base_url"] = env.API_BASE_URL
    if env.TORCH_DEVICE is not None:
        updated.setdefault("model", {})["device"] = env.TORCH_DEVICE
    if env.RANDOM_SEED is not None:
        updated.setdefault("simulation", {})["random_seed"] = env.RANDOM_SEED

    return updated


def load_settings(
    config_path: str | Path | None = None,
    env_file: str | Path | None = None,
    project_root: Path | None = None,
) -> AppSettings:
    """Load and validate configuration from YAML and environment variables."""
    root = (project_root or PROJECT_ROOT).resolve()
    env = EnvOverrides(_env_file=str(env_file)) if env_file is not None else EnvOverrides()

    chosen_config = Path(config_path or env.CONFIG_PATH or DEFAULT_CONFIG_PATH)
    if not chosen_config.is_absolute():
        chosen_config = (root / chosen_config).resolve()

    if not chosen_config.exists():
        raise ConfigurationError(
            f"Configuration file not found: {chosen_config}",
            details={"config_path": str(chosen_config)},
        )

    try:
        with chosen_config.open("r", encoding="utf-8") as handle:
            raw_yaml = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigurationError(
            f"Invalid YAML syntax in configuration file: {chosen_config}",
            details={"error": str(exc)},
        ) from exc

    if not isinstance(raw_yaml, dict):
        raise ConfigurationError(
            "Configuration YAML root must be a mapping.",
            details={"config_path": str(chosen_config)},
        )

    merged = _apply_env_overrides(raw_yaml, env)
    merged["debug"] = env.APP_DEBUG
    merged["project_root"] = root
    merged["config_path"] = chosen_config

    try:
        return AppSettings.model_validate(merged)
    except ValidationError as exc:
        raise ConfigurationError(
            "Configuration validation failed.",
            details=exc.errors(),
        ) from exc


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached application settings."""
    return load_settings()


def clear_settings_cache() -> None:
    """Clear the cached settings instance (primarily for testing)."""
    get_settings.cache_clear()
