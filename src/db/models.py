"""SQLAlchemy ORM models for underground cable profiles, simulations, datasets, models, and predictions."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.db.base import Base, TimestampMixin


class CableProfile(TimestampMixin, Base):
    """Physical and electrical parameters of a monitored underground power cable."""

    __tablename__ = "cable_profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    cable_type: Mapped[str] = mapped_column(String(32), nullable=False)
    rated_voltage_kv: Mapped[float] = mapped_column(Float, nullable=False)
    nominal_frequency_hz: Mapped[float] = mapped_column(Float, nullable=False, default=50.0)
    length_km: Mapped[float] = mapped_column(Float, nullable=False)
    conductor_material: Mapped[str] = mapped_column(String(32), nullable=False, default="copper")
    cross_section_mm2: Mapped[float] = mapped_column(Float, nullable=False, default=240.0)
    resistance_ohm_per_km: Mapped[float] = mapped_column(Float, nullable=False)
    inductance_mh_per_km: Mapped[float] = mapped_column(Float, nullable=False)
    capacitance_uf_per_km: Mapped[float] = mapped_column(Float, nullable=False)
    conductance_s_per_km: Mapped[float] = mapped_column(Float, nullable=False, default=1e-6)
    propagation_velocity_m_per_us: Mapped[float] = mapped_column(Float, nullable=False, default=172.0)
    soil_resistivity_ohm_m: Mapped[float] = mapped_column(Float, nullable=False, default=100.0)
    burial_depth_m: Mapped[float] = mapped_column(Float, nullable=False, default=1.2)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    simulation_runs: Mapped[list[SimulationRun]] = relationship(
        back_populates="cable_profile",
        cascade="all, delete-orphan",
    )
    dataset_records: Mapped[list[DatasetRecord]] = relationship(
        back_populates="cable_profile",
    )
    prediction_logs: Mapped[list[FaultPredictionLog]] = relationship(
        back_populates="cable_profile",
    )


class SimulationRun(TimestampMixin, Base):
    """Metadata tracking synthetic fault simulation batches (Phase 2)."""

    __tablename__ = "simulation_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_uuid: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    cable_profile_id: Mapped[int] = mapped_column(
        ForeignKey("cable_profiles.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="PENDING", index=True)
    num_samples_requested: Mapped[int] = mapped_column(Integer, nullable=False)
    num_samples_generated: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    sampling_rate_hz: Mapped[float] = mapped_column(Float, nullable=False)
    duration_sec: Mapped[float] = mapped_column(Float, nullable=False)
    parameters_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    cable_profile: Mapped[CableProfile] = relationship(back_populates="simulation_runs")
    dataset_records: Mapped[list[DatasetRecord]] = relationship(back_populates="simulation_run")


class DatasetRecord(TimestampMixin, Base):
    """Catalog of generated and preprocessed datasets (Phase 2)."""

    __tablename__ = "dataset_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    simulation_run_id: Mapped[int | None] = mapped_column(
        ForeignKey("simulation_runs.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    cable_profile_id: Mapped[int] = mapped_column(
        ForeignKey("cable_profiles.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    split_type: Mapped[str] = mapped_column(String(16), nullable=False, default="FULL")
    file_path: Mapped[str] = mapped_column(String(512), nullable=False)
    file_format: Mapped[str] = mapped_column(String(16), nullable=False, default="parquet")
    num_samples: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    feature_dim: Mapped[int] = mapped_column(Integer, nullable=False, default=6)
    class_distribution_json: Mapped[dict[str, int]] = mapped_column(JSON, nullable=False, default=dict)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    simulation_run: Mapped[SimulationRun | None] = relationship(back_populates="dataset_records")
    cable_profile: Mapped[CableProfile] = relationship(back_populates="dataset_records")
    model_artifacts: Mapped[list[ModelArtifact]] = relationship(back_populates="dataset")


class ModelArtifact(TimestampMixin, Base):
    """Registry of trained deep learning fault detection & localization checkpoints (Phase 3)."""

    __tablename__ = "model_artifacts"
    __table_args__ = (UniqueConstraint("name", "version", name="uq_model_name_version"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    architecture: Mapped[str] = mapped_column(String(64), nullable=False)
    framework: Mapped[str] = mapped_column(String(32), nullable=False, default="pytorch")
    dataset_id: Mapped[int | None] = mapped_column(
        ForeignKey("dataset_records.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    artifact_path: Mapped[str] = mapped_column(String(512), nullable=False)
    hyperparameters_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    is_production: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    dataset: Mapped[DatasetRecord | None] = relationship(back_populates="model_artifacts")
    prediction_logs: Mapped[list[FaultPredictionLog]] = relationship(back_populates="model_artifact")


class FaultPredictionLog(TimestampMixin, Base):
    """Audit log for fault detection and distance localization predictions (Phase 3/4)."""

    __tablename__ = "fault_prediction_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_uuid: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    cable_profile_id: Mapped[int] = mapped_column(
        ForeignKey("cable_profiles.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    model_artifact_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_artifacts.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    predicted_fault_type: Mapped[str] = mapped_column(String(32), nullable=False)
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_distance_km: Mapped[float | None] = mapped_column(Float, nullable=True)
    actual_fault_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    actual_distance_km: Mapped[float | None] = mapped_column(Float, nullable=True)
    localization_error_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    inference_time_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    diagnostics_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    cable_profile: Mapped[CableProfile] = relationship(back_populates="prediction_logs")
    model_artifact: Mapped[ModelArtifact | None] = relationship(back_populates="prediction_logs")
