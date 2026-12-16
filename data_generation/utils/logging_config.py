"""Logging setup for offline synthetic dataset generation scripts."""

from __future__ import annotations

import logging
from pathlib import Path


def setup_generation_logging(
    log_file: str | Path = "logs/data_generation.log",
    *,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure console and file logging for terminal dataset generation runs."""
    target = Path(log_file)
    target.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("data_generation")
    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if not logger.handlers:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        file_handler = logging.FileHandler(target, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
        logger.addHandler(file_handler)

    return logger
