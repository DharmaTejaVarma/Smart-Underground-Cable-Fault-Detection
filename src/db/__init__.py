"""Database configuration, ORM models, schemas, and repository layer."""

from src.db.base import Base, TimestampMixin
from src.db.models import (
    CableProfile,
    DatasetRecord,
    FaultPredictionLog,
    ModelArtifact,
    SimulationRun,
)
from src.db.repositories import (
    BaseRepository,
    CableProfileRepository,
    DatasetRecordRepository,
    FaultPredictionRepository,
    ModelArtifactRepository,
    SimulationRunRepository,
)
from src.db.session import (
    create_session_factory,
    create_sqlite_engine,
    database_health_check,
    get_db,
    get_engine,
    get_session_factory,
    init_db,
    initialize_database,
    seed_default_cable_profile,
    session_scope,
)

__all__ = [
    "Base",
    "BaseRepository",
    "CableProfile",
    "CableProfileRepository",
    "DatasetRecord",
    "DatasetRecordRepository",
    "FaultPredictionLog",
    "FaultPredictionRepository",
    "ModelArtifact",
    "ModelArtifactRepository",
    "SimulationRun",
    "SimulationRunRepository",
    "TimestampMixin",
    "create_session_factory",
    "create_sqlite_engine",
    "database_health_check",
    "get_db",
    "get_engine",
    "get_session_factory",
    "init_db",
    "initialize_database",
    "seed_default_cable_profile",
    "session_scope",
]
