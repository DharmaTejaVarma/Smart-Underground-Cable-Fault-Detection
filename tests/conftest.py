"""Shared Pytest fixtures with isolated temporary SQLite databases and log files."""

from __future__ import annotations

import logging
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from src.api.main import create_app
from src.core.config import (
    DEFAULT_CONFIG_PATH,
    AppSettings,
    clear_settings_cache,
    load_settings,
)
from src.core.logging import APP_LOGGER_NAME, _clear_managed_handlers
from src.db.models import CableProfile
from src.db.session import (
    create_session_factory,
    create_sqlite_engine,
    init_db,
    reset_db_globals,
    seed_default_cable_profile,
)


@pytest.fixture
def test_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[AppSettings, None, None]:
    """Provide isolated AppSettings writing SQLite DB and logs into tmp_path."""
    db_file = tmp_path / "database" / "test_cable_fault.db"
    log_dir = tmp_path / "logs"

    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("LOG_DIR", str(log_dir))
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    clear_settings_cache()
    reset_db_globals()

    settings = load_settings(
        config_path=DEFAULT_CONFIG_PATH,
        env_file=tmp_path / ".env.nonexistent",
        project_root=tmp_path,
    )
    yield settings

    reset_db_globals()
    clear_settings_cache()
    _clear_managed_handlers(logging.getLogger(APP_LOGGER_NAME))


@pytest.fixture
def db_engine(test_settings: AppSettings) -> Generator[Engine, None, None]:
    """Create and initialize an isolated file-backed SQLite engine."""
    engine = create_sqlite_engine(
        test_settings.resolved_database_url(),
        echo=False,
        enable_wal_mode=True,
    )
    init_db(engine)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def db_session_factory(db_engine: Engine) -> sessionmaker[Session]:
    """Create a sessionmaker bound to the isolated test engine."""
    return create_session_factory(db_engine)


@pytest.fixture
def db_session(db_session_factory: sessionmaker[Session]) -> Generator[Session, None, None]:
    """Provide an isolated SQLAlchemy session per test."""
    session = db_session_factory()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def seeded_cable_profile(
    db_session: Session,
    test_settings: AppSettings,
) -> CableProfile:
    """Seed and return the default CableProfile."""
    profile = seed_default_cable_profile(db_session, test_settings)
    assert profile is not None
    return profile


@pytest.fixture
def api_client(test_settings: AppSettings) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient running full startup/shutdown lifespan."""
    app = create_app(test_settings)
    with TestClient(app) as client:
        yield client
