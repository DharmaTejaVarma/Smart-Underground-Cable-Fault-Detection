"""FastAPI dependency providers for settings, database sessions, and repositories."""

from __future__ import annotations

from collections.abc import Generator

from fastapi import Depends, Request
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from src.core.config import AppSettings
from src.db.repositories import CableProfileRepository
from src.services.job_queue import BackgroundJobManager


def get_app_settings(request: Request) -> AppSettings:
    """Return the active AppSettings bound to FastAPI app.state."""
    return request.app.state.settings


def get_db_engine(request: Request) -> Engine:
    """Return the SQLAlchemy Engine bound to FastAPI app.state."""
    return request.app.state.engine


def get_session_factory(request: Request) -> sessionmaker[Session]:
    """Return SQLAlchemy sessionmaker bound to FastAPI app.state."""
    return request.app.state.session_factory


def get_job_manager(request: Request) -> BackgroundJobManager:
    """Return shared BackgroundJobManager bound to FastAPI app.state."""
    manager = getattr(request.app.state, "job_manager", None)
    if manager is None:
        settings: AppSettings = request.app.state.settings
        manager = BackgroundJobManager(
            settings.resolve_path(settings.dataset.artifacts_dir) / "_job_queue"
        )
        request.app.state.job_manager = manager
    return manager


def get_db_session(request: Request) -> Generator[Session, None, None]:
    """Yield a per-request SQLAlchemy Session with automatic cleanup."""
    session_factory = request.app.state.session_factory
    session: Session = session_factory()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_cable_repository(
    session: Session = Depends(get_db_session),
) -> CableProfileRepository:
    """Provide a CableProfileRepository bound to the current request session."""
    return CableProfileRepository(session)
