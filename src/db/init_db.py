"""CLI entry point for initializing and seeding the SQLite database."""

from __future__ import annotations

from src.core.config import get_settings
from src.core.logging import get_logger, setup_logging
from src.db.session import initialize_database

logger = get_logger("db.init_db")


def main() -> None:
    """Initialize SQLite tables and seed the default cable profile."""
    settings = get_settings()
    setup_logging(settings.logging, project_root=settings.project_root)
    result = initialize_database(settings, seed=True)
    logger.info("SQLite initialization finished: %s", result)


if __name__ == "__main__":
    main()
