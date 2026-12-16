"""Tests for YAML configuration loading, environment overrides, and Pydantic validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.core.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_settings
from src.core.exceptions import ConfigurationError


@pytest.mark.unit
def test_load_default_config_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Default config.yaml loads cleanly and matches cross-section constraints."""
    for var in ("APP_ENV", "DATABASE_URL", "LOG_LEVEL", "LOG_FORMAT", "LOG_DIR", "API_PORT"):
        monkeypatch.delenv(var, raising=False)

    settings = load_settings(
        config_path=DEFAULT_CONFIG_PATH,
        env_file=tmp_path / ".env.missing",
        project_root=PROJECT_ROOT,
    )

    assert settings.project.name == "Smart Underground Cable Fault Detection"
    assert settings.cable.cable_type == "XLPE"
    assert settings.cable.length_km == pytest.approx(10.0)
    assert len(settings.simulation.fault_types) == settings.model.num_fault_classes
    assert (
        settings.dataset.train_ratio + settings.dataset.val_ratio + settings.dataset.test_ratio
        == pytest.approx(1.0)
    )
    assert settings.database.url.startswith("sqlite")


@pytest.mark.unit
def test_env_overrides_applied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment variables override YAML defaults cleanly."""
    custom_db = tmp_path / "custom.db"
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    monkeypatch.setenv("LOG_FORMAT", "json")
    monkeypatch.setenv("API_PORT", "9090")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{custom_db.as_posix()}")

    settings = load_settings(
        config_path=DEFAULT_CONFIG_PATH,
        env_file=tmp_path / ".env.missing",
        project_root=tmp_path,
    )

    assert settings.project.environment == "production"
    assert settings.logging.level == "WARNING"
    assert settings.logging.format == "json"
    assert settings.api.port == 9090
    assert settings.resolved_database_url() == f"sqlite:///{custom_db.resolve().as_posix()}"


@pytest.mark.unit
def test_invalid_dataset_split_ratios_raise_configuration_error(tmp_path: Path) -> None:
    """Dataset train/val/test ratios not summing to 1.0 fail validation."""
    with DEFAULT_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    raw["dataset"]["train_ratio"] = 0.60
    raw["dataset"]["val_ratio"] = 0.30
    raw["dataset"]["test_ratio"] = 0.30

    bad_config = tmp_path / "bad_split.yaml"
    with bad_config.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(raw, handle)

    with pytest.raises(ConfigurationError, match="Configuration validation failed"):
        load_settings(config_path=bad_config, env_file=tmp_path / ".env.missing", project_root=tmp_path)


@pytest.mark.unit
def test_fault_location_exceeding_cable_length_raises_configuration_error(tmp_path: Path) -> None:
    """Simulation fault location range cannot exceed configured cable length."""
    with DEFAULT_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    raw["simulation"]["fault_location_km_range"] = [0.5, 25.0]
    bad_config = tmp_path / "bad_length.yaml"
    with bad_config.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(raw, handle)

    with pytest.raises(ConfigurationError, match="Configuration validation failed"):
        load_settings(config_path=bad_config, env_file=tmp_path / ".env.missing", project_root=tmp_path)


@pytest.mark.unit
def test_missing_config_file_raises_configuration_error(tmp_path: Path) -> None:
    """Missing YAML file raises a structured ConfigurationError."""
    with pytest.raises(ConfigurationError, match="Configuration file not found"):
        load_settings(
            config_path=tmp_path / "does_not_exist.yaml",
            env_file=tmp_path / ".env.missing",
            project_root=tmp_path,
        )
