"""Pydantic schemas for database records and API data transfer objects."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class CableProfileBase(BaseModel):
    """Shared fields for underground cable profiles."""

    name: str = Field(min_length=2, max_length=120)
    cable_type: Literal["XLPE", "PILC", "EPR"] = "XLPE"
    rated_voltage_kv: float = Field(gt=0)
    nominal_frequency_hz: float = Field(gt=0, default=50.0)
    length_km: float = Field(gt=0)
    conductor_material: Literal["copper", "aluminum"] = "copper"
    cross_section_mm2: float = Field(gt=0, default=240.0)
    resistance_ohm_per_km: float = Field(gt=0)
    inductance_mh_per_km: float = Field(gt=0)
    capacitance_uf_per_km: float = Field(gt=0)
    conductance_s_per_km: float = Field(ge=0, default=1e-6)
    propagation_velocity_m_per_us: float = Field(gt=0, default=172.0)
    soil_resistivity_ohm_m: float = Field(gt=0, default=100.0)
    burial_depth_m: float = Field(gt=0, default=1.2)
    description: str | None = None
    is_active: bool = True


class CableProfileCreate(CableProfileBase):
    """Schema for creating a new underground cable profile."""


class CableProfileUpdate(BaseModel):
    """Partial update schema for underground cable profiles."""

    name: str | None = Field(default=None, min_length=2, max_length=120)
    cable_type: Literal["XLPE", "PILC", "EPR"] | None = None
    rated_voltage_kv: float | None = Field(default=None, gt=0)
    nominal_frequency_hz: float | None = Field(default=None, gt=0)
    length_km: float | None = Field(default=None, gt=0)
    conductor_material: Literal["copper", "aluminum"] | None = None
    cross_section_mm2: float | None = Field(default=None, gt=0)
    resistance_ohm_per_km: float | None = Field(default=None, gt=0)
    inductance_mh_per_km: float | None = Field(default=None, gt=0)
    capacitance_uf_per_km: float | None = Field(default=None, gt=0)
    conductance_s_per_km: float | None = Field(default=None, ge=0)
    propagation_velocity_m_per_us: float | None = Field(default=None, gt=0)
    soil_resistivity_ohm_m: float | None = Field(default=None, gt=0)
    burial_depth_m: float | None = Field(default=None, gt=0)
    description: str | None = None
    is_active: bool | None = None


class CableProfileRead(CableProfileBase):
    """Response schema for a stored cable profile."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    updated_at: datetime


class SimulationRunCreate(BaseModel):
    """Schema for registering a simulation run record."""

    run_uuid: str = Field(min_length=1, max_length=64)
    cable_profile_id: int = Field(gt=0)
    status: Literal["PENDING", "RUNNING", "COMPLETED", "FAILED"] = "PENDING"
    num_samples_requested: int = Field(gt=0)
    num_samples_generated: int = Field(ge=0, default=0)
    sampling_rate_hz: float = Field(gt=0)
    duration_sec: float = Field(gt=0)
    parameters_json: dict[str, Any] = Field(default_factory=dict)


class SimulationRunRead(SimulationRunCreate):
    """Response schema for a simulation run."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    error_message: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class DatasetRecordCreate(BaseModel):
    """Schema for registering a dataset artifact."""

    name: str = Field(min_length=2, max_length=120)
    simulation_run_id: int | None = None
    cable_profile_id: int = Field(gt=0)
    split_type: Literal["FULL", "TRAIN", "VAL", "TEST"] = "FULL"
    file_path: str = Field(min_length=1, max_length=512)
    file_format: Literal["parquet", "csv", "npz", "npy"] = "parquet"
    num_samples: int = Field(ge=0, default=0)
    feature_dim: int = Field(gt=0, default=6)
    class_distribution_json: dict[str, int] = Field(default_factory=dict)
    metadata_json: dict[str, Any] = Field(default_factory=dict)


class DatasetRecordRead(DatasetRecordCreate):
    """Response schema for a dataset record."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    updated_at: datetime


class ModelArtifactCreate(BaseModel):
    """Schema for registering a model artifact."""

    name: str = Field(min_length=2, max_length=120)
    version: str = Field(min_length=1, max_length=64)
    architecture: str = Field(min_length=1, max_length=64)
    framework: str = "pytorch"
    dataset_id: int | None = None
    artifact_path: str = Field(min_length=1, max_length=512)
    hyperparameters_json: dict[str, Any] = Field(default_factory=dict)
    metrics_json: dict[str, Any] = Field(default_factory=dict)
    is_production: bool = False


class ModelArtifactRead(ModelArtifactCreate):
    """Response schema for a model artifact."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    updated_at: datetime


class FaultPredictionCreate(BaseModel):
    """Schema for logging a fault prediction event."""

    request_uuid: str = Field(min_length=1, max_length=64)
    cable_profile_id: int = Field(gt=0)
    model_artifact_id: int | None = None
    predicted_fault_type: str = Field(min_length=1, max_length=32)
    confidence_score: float = Field(ge=0.0, le=1.0)
    predicted_distance_km: float | None = Field(default=None, ge=0.0)
    actual_fault_type: str | None = None
    actual_distance_km: float | None = Field(default=None, ge=0.0)
    localization_error_m: float | None = Field(default=None, ge=0.0)
    inference_time_ms: float | None = Field(default=None, ge=0.0)
    diagnostics_json: dict[str, Any] = Field(default_factory=dict)


class FaultPredictionRead(FaultPredictionCreate):
    """Response schema for a logged fault prediction."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    updated_at: datetime
