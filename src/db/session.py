"""SQLite database engine, declarative base, initialization, and session management."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import Engine, create_engine, event, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from src.core.config import AppSettings, get_settings
from src.core.exceptions import DatabaseError
from src.core.logging import get_logger
from src.db.base import Base, TimestampMixin, utc_now

if TYPE_CHECKING:
    from src.db.models import CableProfile

logger = get_logger("db.session")


def _is_memory_sqlite(database_url: str) -> bool:
    parsed = make_url(database_url)
    return parsed.database in (None, "", ":memory:")


def _ensure_sqlite_directory(database_url: str) -> None:
    if _is_memory_sqlite(database_url):
        return
    parsed = make_url(database_url)
    if parsed.database:
        db_path = Path(parsed.database)
        db_path.parent.mkdir(parents=True, exist_ok=True)


def create_sqlite_engine(
    database_url: str,
    *,
    echo: bool = False,
    pool_pre_ping: bool = True,
    enable_wal_mode: bool = True,
) -> Engine:
    """Create and configure a SQLAlchemy Engine for SQLite."""
    _ensure_sqlite_directory(database_url)
    is_memory = _is_memory_sqlite(database_url)

    engine_kwargs: dict[str, Any] = {
        "echo": echo,
        "pool_pre_ping": pool_pre_ping,
        "connect_args": {"check_same_thread": False},
    }
    if is_memory:
        engine_kwargs["poolclass"] = StaticPool

    engine = create_engine(database_url, **engine_kwargs)

    @event.listens_for(engine, "connect")
    def _configure_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON;")
            if enable_wal_mode and not is_memory:
                cursor.execute("PRAGMA journal_mode=WAL;")
                cursor.execute("PRAGMA synchronous=NORMAL;")
        finally:
            cursor.close()

    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a configured SQLAlchemy sessionmaker bound to the given engine."""
    return sessionmaker(
        bind=engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
        class_=Session,
    )


_default_engine: Engine | None = None
_default_session_factory: sessionmaker[Session] | None = None


def get_engine(settings: AppSettings | None = None) -> Engine:
    """Return the shared default SQLAlchemy Engine, initializing lazily."""
    global _default_engine
    if _default_engine is None:
        cfg = settings or get_settings()
        _default_engine = create_sqlite_engine(
            cfg.resolved_database_url(),
            echo=cfg.database.echo,
            pool_pre_ping=cfg.database.pool_pre_ping,
            enable_wal_mode=cfg.database.enable_wal_mode,
        )
    return _default_engine


def get_session_factory(settings: AppSettings | None = None) -> sessionmaker[Session]:
    """Return the shared default sessionmaker."""
    global _default_session_factory
    if _default_session_factory is None:
        _default_session_factory = create_session_factory(get_engine(settings))
    return _default_session_factory


def reset_db_globals() -> None:
    """Dispose and reset cached global engine/sessionmaker (primarily for testing)."""
    global _default_engine, _default_session_factory
    if _default_engine is not None:
        _default_engine.dispose()
    _default_engine = None
    _default_session_factory = None


def init_db(engine: Engine | None = None) -> list[str]:
    """Create all ORM tables in SQLite and return the list of table names."""
    # Ensure ORM models are imported and registered on Base.metadata.
    import src.db.models  # noqa: F401

    target_engine = engine or get_engine()
    try:
        Base.metadata.create_all(bind=target_engine)
        tables = sorted(inspect(target_engine).get_table_names())
        logger.info("Initialized SQLite database with tables: %s", tables)
        return tables
    except SQLAlchemyError as exc:
        logger.exception("Failed to initialize SQLite database schema.")
        raise DatabaseError(
            "Failed to initialize SQLite database schema.",
            details={"error": str(exc)},
        ) from exc


def seed_default_cable_profile(
    session: Session,
    settings: AppSettings | None = None,
) -> CableProfile | None:
    """Insert the default cable profile from config.yaml if no profiles exist."""
    from src.db.models import CableProfile

    cfg = settings or get_settings()
    existing_count = session.query(CableProfile).count()
    if existing_count > 0:
        return None

    cable_cfg = cfg.cable
    profile = CableProfile(
        name=cable_cfg.default_profile_name,
        cable_type=cable_cfg.cable_type,
        rated_voltage_kv=cable_cfg.rated_voltage_kv,
        nominal_frequency_hz=cable_cfg.nominal_frequency_hz,
        length_km=cable_cfg.length_km,
        conductor_material=cable_cfg.conductor_material,
        cross_section_mm2=cable_cfg.cross_section_mm2,
        resistance_ohm_per_km=cable_cfg.resistance_ohm_per_km,
        inductance_mh_per_km=cable_cfg.inductance_mh_per_km,
        capacitance_uf_per_km=cable_cfg.capacitance_uf_per_km,
        conductance_s_per_km=cable_cfg.conductance_s_per_km,
        propagation_velocity_m_per_us=cable_cfg.propagation_velocity_m_per_us,
        soil_resistivity_ohm_m=cable_cfg.soil_resistivity_ohm_m,
        burial_depth_m=cable_cfg.burial_depth_m,
        description="Default underground cable profile seeded from config.yaml.",
        is_active=True,
    )
    session.add(profile)
    session.commit()
    session.refresh(profile)
    logger.info("Seeded default cable profile '%s'.", profile.name)
    return profile


def database_health_check(engine: Engine | None = None) -> dict[str, Any]:
    """Verify SQLite connectivity and inspect registered tables."""
    target_engine = engine or get_engine()
    try:
        with target_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            fk_enabled = conn.execute(text("PRAGMA foreign_keys")).scalar()
            journal_mode = conn.execute(text("PRAGMA journal_mode")).scalar()
        tables = sorted(inspect(target_engine).get_table_names())
        return {
            "connected": True,
            "dialect": target_engine.dialect.name,
            "foreign_keys_enabled": bool(fk_enabled),
            "journal_mode": str(journal_mode) if journal_mode is not None else "unknown",
            "tables": tables,
        }
    except SQLAlchemyError as exc:
        logger.exception("SQLite health check failed.")
        raise DatabaseError(
            "Database health check failed.",
            details={"error": str(exc)},
        ) from exc


@contextmanager
def session_scope(
    session_factory: sessionmaker[Session] | None = None,
) -> Generator[Session, None, None]:
    """Transactional context manager for scripts and Streamlit UI operations."""
    factory = session_factory or get_session_factory()
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a SQLAlchemy Session."""
    session = get_session_factory()()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def initialize_database(
    settings: AppSettings | None = None,
    *,
    seed: bool = True,
) -> dict[str, Any]:
    """Initialize SQLite schema, optionally seed defaults, and return health details."""
    cfg = settings or get_settings()
    engine = get_engine(cfg)
    tables = init_db(engine)
    seeded_profile_name: str | None = None
    if seed:
        with session_scope(get_session_factory(cfg)) as session:
            seeded = seed_default_cable_profile(session, cfg)
            if seeded is not None:
                seeded_profile_name = seeded.name
    health = database_health_check(engine)
    return {
        "tables": tables,
        "seeded_profile": seeded_profile_name,
        "health": health,
    }
