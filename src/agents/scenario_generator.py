"""Scenario generation and configuration validation controller for the AI agent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.core.config import AppSettings, get_settings
from src.core.exceptions import DomainValidationError
from src.dataset.batch_generator import (
    BatchScenarioConfig,
    GeneratedScenarioBatch,
    SavedBatchArtifacts,
    ScenarioBatchGenerator,
)


class ScenarioGeneratorController:
    """Validates batch configurations and generates reproducible fault scenario manifests."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()
        self.batch_generator = ScenarioBatchGenerator(self.settings)

    def validate_configuration(self, config_payload: dict[str, Any] | BatchScenarioConfig) -> dict[str, Any]:
        """Validate a BatchScenarioConfig against schema and physical cable invariants."""
        try:
            cfg = (
                config_payload
                if isinstance(config_payload, BatchScenarioConfig)
                else BatchScenarioConfig.model_validate(config_payload)
            )
        except (ValidationError, DomainValidationError) as exc:
            errors = exc.errors() if isinstance(exc, ValidationError) else [{"msg": exc.message}]
            return {
                "valid": False,
                "errors": [str(e.get("msg", e)) for e in errors],
                "config": None,
            }

        sampling = cfg.sampling_config
        errors: list[str] = []
        if sampling.pre_fault_duration_sec >= sampling.duration_sec:
            errors.append("pre_fault_duration_sec must be strictly less than duration_sec.")
        expected_samples = int(round(sampling.duration_sec * sampling.sampling_rate_hz))
        if expected_samples < 10:
            errors.append("duration_sec * sampling_rate_hz must produce at least 10 samples.")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "config": cfg.model_dump(mode="json") if not errors else None,
        }

    def generate(
        self,
        config: BatchScenarioConfig,
        *,
        output_dir: Path | None = None,
    ) -> tuple[GeneratedScenarioBatch, SavedBatchArtifacts]:
        """Generate unique scenarios and save structured JSON/CSV/Parquet artifacts."""
        validation = self.validate_configuration(config)
        if not validation["valid"]:
            raise DomainValidationError(
                f"Invalid batch scenario configuration: {'; '.join(validation['errors'])}",
                details={"errors": validation["errors"]},
            )
        batch = self.batch_generator.generate(config)
        artifacts = self.batch_generator.save_batch(batch, output_dir=output_dir)
        return batch, artifacts
