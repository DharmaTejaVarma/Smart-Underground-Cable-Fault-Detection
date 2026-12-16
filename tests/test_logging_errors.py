"""Tests for structured logging, request ID correlation, and exception formatting."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from src.core.config import LoggingConfig
from src.core.exceptions import NotFoundError, build_error_payload
from src.core.logging import (
    APP_LOGGER_NAME,
    _clear_managed_handlers,
    get_logger,
    reset_request_id,
    set_request_id,
    setup_logging,
)


@pytest.mark.unit
def test_structured_logging_writes_rotating_file_with_request_id(tmp_path: Path) -> None:
    """Verify setup_logging writes formatted records with request_id to log file."""
    cfg = LoggingConfig(
        level="DEBUG",
        format="structured",
        log_dir="logs",
        log_file="unit_test.log",
        max_bytes=1024 * 1024,
        backup_count=2,
    )
    try:
        setup_logging(cfg, project_root=tmp_path)
        logger = get_logger("tests.sample")
        token = set_request_id("req-abc-123")
        try:
            logger.info("Structured log verification message")
        finally:
            reset_request_id(token)

        log_path = tmp_path / "logs" / "unit_test.log"
        assert log_path.exists()
        contents = log_path.read_text(encoding="utf-8")
        assert "req=req-abc-123" in contents
        assert "Structured log verification message" in contents
    finally:
        _clear_managed_handlers(logging.getLogger(APP_LOGGER_NAME))


@pytest.mark.unit
def test_json_logging_produces_valid_json_lines(tmp_path: Path) -> None:
    """Verify JSON log format produces parseable JSON objects."""
    cfg = LoggingConfig(
        level="INFO",
        format="json",
        log_dir="logs",
        log_file="json_test.log",
        max_bytes=1024 * 1024,
        backup_count=2,
    )
    try:
        setup_logging(cfg, project_root=tmp_path)
        logger = get_logger("tests.json")
        token = set_request_id("req-json-42")
        try:
            logger.warning("JSON alert event")
        finally:
            reset_request_id(token)

        log_path = tmp_path / "logs" / "json_test.log"
        lines = [line for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) >= 1
        parsed = json.loads(lines[-1])
        assert parsed["level"] == "WARNING"
        assert parsed["request_id"] == "req-json-42"
        assert parsed["message"] == "JSON alert event"
    finally:
        _clear_managed_handlers(logging.getLogger(APP_LOGGER_NAME))


@pytest.mark.unit
def test_exception_and_error_payload_structure() -> None:
    """Verify domain exception metadata and standardized JSON error envelope."""
    exc = NotFoundError("Cable missing", details={"id": 99})
    payload = build_error_payload(
        code=exc.error_code,
        message=exc.message,
        details=exc.details,
        request_id="req-err-1",
    )

    assert exc.status_code == 404
    assert payload["success"] is False
    assert payload["error"]["code"] == "NOT_FOUND"
    assert payload["error"]["message"] == "Cable missing"
    assert payload["error"]["details"] == {"id": 99}
    assert payload["error"]["request_id"] == "req-err-1"
    assert "timestamp" in payload["error"]
