"""Application logging setup with context-aware request correlation."""

from __future__ import annotations

import json
import logging
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.core.config import LoggingConfig

_request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")

APP_LOGGER_NAME = "src"
_MANAGED_HANDLER_ATTR = "_cable_fault_managed_handler"


def get_request_id() -> str:
    """Return the active correlation request ID from context."""
    return _request_id_ctx.get()


def set_request_id(request_id: str) -> Token[str]:
    """Set the correlation request ID in the current execution context."""
    return _request_id_ctx.set(request_id)


def reset_request_id(token: Token[str]) -> None:
    """Restore the previous correlation request ID."""
    _request_id_ctx.reset(token)


class RequestContextFilter(logging.Filter):
    """Inject the current request_id into every emitted LogRecord."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = get_request_id()
        return True


class JsonLogFormatter(logging.Formatter):
    """Format log records as single-line structured JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", get_request_id()),
            "message": record.getMessage(),
            "module": record.module,
            "line": record.lineno,
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def _build_formatter(log_format: str) -> logging.Formatter:
    if log_format.lower() == "json":
        return JsonLogFormatter()
    return logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | req=%(request_id)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _clear_managed_handlers(target_logger: logging.Logger) -> None:
    for handler in list(target_logger.handlers):
        if getattr(handler, _MANAGED_HANDLER_ATTR, False):
            target_logger.removeHandler(handler)
            handler.close()


def setup_logging(
    logging_config: LoggingConfig,
    *,
    project_root: Path | None = None,
) -> logging.Logger:
    """Configure structured console and rotating file logging idempotently."""
    base_dir = project_root or Path(__file__).resolve().parents[2]
    log_dir = Path(logging_config.log_dir)
    if not log_dir.is_absolute():
        log_dir = base_dir / log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file_path = log_dir / logging_config.log_file

    level = getattr(logging, logging_config.level.upper(), logging.INFO)
    formatter = _build_formatter(logging_config.format)
    context_filter = RequestContextFilter()

    app_logger = logging.getLogger(APP_LOGGER_NAME)
    app_logger.setLevel(level)
    app_logger.propagate = True
    _clear_managed_handlers(app_logger)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(context_filter)
    setattr(stream_handler, _MANAGED_HANDLER_ATTR, True)

    file_handler = RotatingFileHandler(
        filename=log_file_path,
        maxBytes=logging_config.max_bytes,
        backupCount=logging_config.backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(context_filter)
    setattr(file_handler, _MANAGED_HANDLER_ATTR, True)

    app_logger.addHandler(stream_handler)
    app_logger.addHandler(file_handler)

    # Keep third-party library logs quiet unless debugging.
    noisy_level = logging.INFO if level <= logging.DEBUG else logging.WARNING
    logging.getLogger("sqlalchemy.engine").setLevel(noisy_level)
    logging.getLogger("httpx").setLevel(noisy_level)

    return app_logger


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger under the application hierarchy."""
    if name.startswith(f"{APP_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{APP_LOGGER_NAME}.{name}")
