"""Repository pattern abstractions for SQLite persistence."""

from __future__ import annotations

from typing import Any, Generic, TypeVar

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from src.core.exceptions import ConflictError, DatabaseError, NotFoundError
from src.db.base import Base
from src.db.models import (
    CableProfile,
    DatasetRecord,
    FaultPredictionLog,
    ModelArtifact,
    SimulationRun,
)
from src.db.schemas import (
    CableProfileCreate,
    CableProfileUpdate,
    DatasetRecordCreate,
    FaultPredictionCreate,
    ModelArtifactCreate,
    SimulationRunCreate,
)

ModelT = TypeVar("ModelT", bound=Base)


class BaseRepository(Generic[ModelT]):
    """Generic CRUD repository providing consistent persistence and error translation."""

    def __init__(self, session: Session, model_cls: type[ModelT]) -> None:
        self.session = session
        self.model_cls = model_cls

    def get_by_id(self, record_id: int) -> ModelT | None:
        """Fetch a single entity by primary key, or None if absent."""
        return self.session.get(self.model_cls, record_id)

    def get_or_raise(self, record_id: int) -> ModelT:
        """Fetch a single entity by primary key or raise NotFoundError."""
        instance = self.get_by_id(record_id)
        if instance is None:
            raise NotFoundError(
                f"{self.model_cls.__name__} with id={record_id} was not found.",
                details={"model": self.model_cls.__name__, "id": record_id},
            )
        return instance

    def list_all(self, *, offset: int = 0, limit: int = 100) -> list[ModelT]:
        """Return paginated entities ordered by primary key ascending."""
        stmt = select(self.model_cls).order_by(self.model_cls.id.asc()).offset(offset).limit(limit)
        return list(self.session.scalars(stmt).all())

    def count(self) -> int:
        """Return total number of rows for this model."""
        stmt = select(func.count()).select_from(self.model_cls)
        return int(self.session.scalar(stmt) or 0)

    def create(self, instance: ModelT) -> ModelT:
        """Persist a new ORM entity and refresh generated fields."""
        try:
            self.session.add(instance)
            self.session.commit()
            self.session.refresh(instance)
            return instance
        except IntegrityError as exc:
            self.session.rollback()
            raise ConflictError(
                f"Constraint violation while creating {self.model_cls.__name__}.",
                details={"error": str(exc.orig) if exc.orig else str(exc)},
            ) from exc
        except SQLAlchemyError as exc:
            self.session.rollback()
            raise DatabaseError(
                f"Failed to create {self.model_cls.__name__}.",
                details={"error": str(exc)},
            ) from exc

    def update(self, instance: ModelT, updates: dict[str, Any]) -> ModelT:
        """Apply partial field updates to an existing ORM entity."""
        for field_name, value in updates.items():
            if hasattr(instance, field_name):
                setattr(instance, field_name, value)
        try:
            self.session.add(instance)
            self.session.commit()
            self.session.refresh(instance)
            return instance
        except IntegrityError as exc:
            self.session.rollback()
            raise ConflictError(
                f"Constraint violation while updating {self.model_cls.__name__}.",
                details={"error": str(exc.orig) if exc.orig else str(exc)},
            ) from exc
        except SQLAlchemyError as exc:
            self.session.rollback()
            raise DatabaseError(
                f"Failed to update {self.model_cls.__name__}.",
                details={"error": str(exc)},
            ) from exc

    def delete(self, instance: ModelT) -> None:
        """Delete an existing ORM entity."""
        try:
            self.session.delete(instance)
            self.session.commit()
        except IntegrityError as exc:
            self.session.rollback()
            raise ConflictError(
                f"Cannot delete {self.model_cls.__name__} because dependent records exist.",
                details={"error": str(exc.orig) if exc.orig else str(exc)},
            ) from exc
        except SQLAlchemyError as exc:
            self.session.rollback()
            raise DatabaseError(
                f"Failed to delete {self.model_cls.__name__}.",
                details={"error": str(exc)},
            ) from exc


class CableProfileRepository(BaseRepository[CableProfile]):
    """Repository for underground cable profile configurations."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, CableProfile)

    def get_by_name(self, name: str) -> CableProfile | None:
        stmt = select(CableProfile).where(CableProfile.name == name)
        return self.session.scalar(stmt)

    def list_active(self) -> list[CableProfile]:
        stmt = (
            select(CableProfile)
            .where(CableProfile.is_active.is_(True))
            .order_by(CableProfile.id.asc())
        )
        return list(self.session.scalars(stmt).all())

    def create_from_schema(self, payload: CableProfileCreate) -> CableProfile:
        return self.create(CableProfile(**payload.model_dump()))

    def update_from_schema(
        self, record_id: int, payload: CableProfileUpdate
    ) -> CableProfile:
        instance = self.get_or_raise(record_id)
        updates = payload.model_dump(exclude_unset=True)
        return self.update(instance, updates)


class SimulationRunRepository(BaseRepository[SimulationRun]):
    """Repository for synthetic simulation run tracking."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, SimulationRun)

    def get_by_uuid(self, run_uuid: str) -> SimulationRun | None:
        stmt = select(SimulationRun).where(SimulationRun.run_uuid == run_uuid)
        return self.session.scalar(stmt)

    def list_by_status(self, status: str) -> list[SimulationRun]:
        stmt = (
            select(SimulationRun)
            .where(SimulationRun.status == status)
            .order_by(SimulationRun.created_at.desc())
        )
        return list(self.session.scalars(stmt).all())

    def list_by_cable_profile(self, cable_profile_id: int) -> list[SimulationRun]:
        stmt = (
            select(SimulationRun)
            .where(SimulationRun.cable_profile_id == cable_profile_id)
            .order_by(SimulationRun.created_at.desc())
        )
        return list(self.session.scalars(stmt).all())

    def create_from_schema(self, payload: SimulationRunCreate) -> SimulationRun:
        return self.create(SimulationRun(**payload.model_dump()))


class DatasetRecordRepository(BaseRepository[DatasetRecord]):
    """Repository for generated and processed dataset metadata."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, DatasetRecord)

    def get_by_name(self, name: str) -> DatasetRecord | None:
        stmt = select(DatasetRecord).where(DatasetRecord.name == name)
        return self.session.scalar(stmt)

    def list_by_cable_profile(self, cable_profile_id: int) -> list[DatasetRecord]:
        stmt = (
            select(DatasetRecord)
            .where(DatasetRecord.cable_profile_id == cable_profile_id)
            .order_by(DatasetRecord.created_at.desc())
        )
        return list(self.session.scalars(stmt).all())

    def create_from_schema(self, payload: DatasetRecordCreate) -> DatasetRecord:
        return self.create(DatasetRecord(**payload.model_dump()))


class ModelArtifactRepository(BaseRepository[ModelArtifact]):
    """Repository for trained PyTorch model artifact metadata."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, ModelArtifact)

    def get_by_name_version(self, name: str, version: str) -> ModelArtifact | None:
        stmt = select(ModelArtifact).where(
            ModelArtifact.name == name,
            ModelArtifact.version == version,
        )
        return self.session.scalar(stmt)

    def get_production_model(self) -> ModelArtifact | None:
        stmt = (
            select(ModelArtifact)
            .where(ModelArtifact.is_production.is_(True))
            .order_by(ModelArtifact.updated_at.desc())
        )
        return self.session.scalars(stmt).first()

    def create_from_schema(self, payload: ModelArtifactCreate) -> ModelArtifact:
        return self.create(ModelArtifact(**payload.model_dump()))


class FaultPredictionRepository(BaseRepository[FaultPredictionLog]):
    """Repository for fault detection and localization inference logs."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, FaultPredictionLog)

    def get_by_request_uuid(self, request_uuid: str) -> FaultPredictionLog | None:
        stmt = select(FaultPredictionLog).where(
            FaultPredictionLog.request_uuid == request_uuid
        )
        return self.session.scalar(stmt)

    def list_recent(self, *, limit: int = 20) -> list[FaultPredictionLog]:
        stmt = (
            select(FaultPredictionLog)
            .order_by(FaultPredictionLog.created_at.desc(), FaultPredictionLog.id.desc())
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def create_from_schema(self, payload: FaultPredictionCreate) -> FaultPredictionLog:
        return self.create(FaultPredictionLog(**payload.model_dump()))
