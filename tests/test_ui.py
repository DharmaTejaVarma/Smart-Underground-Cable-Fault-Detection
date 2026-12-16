"""Smoke tests for the Streamlit UI module and dashboard helpers."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest
import requests

from src.core.config import AppSettings
from src.ui import app as ui_app
from src.ui.views import (
    FAULT_CLASS_ORDER,
    PAGE_NAMES,
    _format_cable_health_label,
    _format_high_r_label,
    _format_location_label,
    _parse_and_validate_uploaded_waveform,
)


@pytest.mark.smoke
def test_ui_helpers_and_database_bootstrap(test_settings: AppSettings) -> None:
    """Verify UI phase roadmap and isolated SQLite bootstrap helper."""
    roadmap = ui_app.build_phase_roadmap()
    assert len(roadmap) >= 4
    assert roadmap[0]["Phase"] == "Phase 1"
    assert roadmap[0]["Status"] == "Active / Ready"

    summary = ui_app.bootstrap_local_database(test_settings)
    assert summary["health"]["connected"] is True
    assert summary["counts"]["cable_profiles"] == 1
    assert len(summary["profiles"]) == 1


@pytest.mark.smoke
def test_fetch_api_health_handles_unreachable_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify UI API health check returns clean offline state on connection error."""

    def _raise_conn_error(*_args, **_kwargs):
        raise requests.ConnectionError("Backend not running")

    monkeypatch.setattr(ui_app.requests, "get", _raise_conn_error)

    status = ui_app.fetch_api_health("http://127.0.0.1:59999")
    assert status["reachable"] is False
    assert status["status_code"] is None
    assert "Backend not running" in status["error"]


@pytest.mark.smoke
def test_streamlit_apptest_renders_overview_without_errors(
    test_settings: AppSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Streamlit entry point renders cleanly via AppTest using isolated tmp_path DB."""
    from streamlit.testing.v1 import AppTest

    def _raise_offline(*_args, **_kwargs):
        raise requests.ConnectionError("Backend not running in test")

    monkeypatch.setattr(requests, "get", _raise_offline)

    at = AppTest.from_file(str(ui_app.PROJECT_ROOT / "src" / "ui" / "app.py"), default_timeout=15)
    at.run()

    assert not at.exception
    assert len(at.title) == 1
    assert "Smart Underground Cable Fault Detection" in at.title[0].value
    assert list(at.sidebar.radio[0].options) == [
        "Dashboard",
        "Fault Detection & Localization",
        "Diagnosis History",
        "Reports",
    ]


@pytest.mark.smoke
def test_ui_fault_labels_and_formatting_contracts() -> None:
    """Verify exact 6 fault class labels, LLL consistency, and diagnostic text rules."""
    assert PAGE_NAMES == [
        "Dashboard",
        "Fault Detection & Localization",
        "Diagnosis History",
        "Reports",
    ]
    assert FAULT_CLASS_ORDER == ("LG", "LL", "LLG", "LLL", "HIGH_R", "HEALTHY")
    assert "LLLG" not in FAULT_CLASS_ORDER

    assert _format_location_label("HEALTHY", 4.5, is_healthy=True) == "No fault location applicable"
    assert _format_location_label("LG", 6.42, is_healthy=False) == "6.42 km"
    assert _format_high_r_label(True) == "High-Resistance Detected"
    assert _format_high_r_label(False) == "High-Resistance Not Detected"
    assert _format_cable_health_label("HEALTHY", True) == "HEALTHY"
    assert _format_cable_health_label("LG", False) == "FAULTY"


@pytest.mark.smoke
def test_uploaded_waveform_validation() -> None:
    """Verify six-channel upload validation accepts (T,6)/(6,T)/CSV and rejects malformed inputs."""
    rng = np.random.default_rng(7)
    valid = rng.normal(size=(128, 6)).astype(np.float32)

    buf_npy = io.BytesIO()
    np.save(buf_npy, valid)
    parsed, err = _parse_and_validate_uploaded_waveform(buf_npy.getvalue(), "sample.npy")
    assert err is None
    assert parsed is not None and parsed.shape == (128, 6)

    # Auto-orient (6, T) -> (T, 6)
    buf_t = io.BytesIO()
    np.save(buf_t, valid.T)
    parsed_t, err_t = _parse_and_validate_uploaded_waveform(buf_t.getvalue(), "transposed.npy")
    assert err_t is None
    assert parsed_t is not None and parsed_t.shape == (128, 6)

    # Named CSV columns
    df = pd.DataFrame(valid, columns=["Va", "Vb", "Vc", "Ia", "Ib", "Ic"])
    parsed_csv, err_csv = _parse_and_validate_uploaded_waveform(df.to_csv(index=False).encode("utf-8"), "wf.csv")
    assert err_csv is None
    assert parsed_csv is not None and parsed_csv.shape == (128, 6)

    # Reject missing column
    bad_df = pd.DataFrame(valid[:, :5], columns=["Va", "Vb", "Vc", "Ia", "Ib"])
    bad_parsed, bad_err = _parse_and_validate_uploaded_waveform(bad_df.to_csv(index=False).encode("utf-8"), "bad.csv")
    assert bad_parsed is None and bad_err is not None

    # Reject NaN values
    nan_arr = valid.copy()
    nan_arr[10, 2] = np.nan
    buf_nan = io.BytesIO()
    np.save(buf_nan, nan_arr)
    nan_parsed, nan_err = _parse_and_validate_uploaded_waveform(buf_nan.getvalue(), "nan.npy")
    assert nan_parsed is None and nan_err is not None and "NaN" in nan_err

    # Reject flatline signal
    flat_arr = np.ones((64, 6), dtype=np.float32)
    buf_flat = io.BytesIO()
    np.save(buf_flat, flat_arr)
    flat_parsed, flat_err = _parse_and_validate_uploaded_waveform(buf_flat.getvalue(), "flat.npy")
    assert flat_parsed is None and flat_err is not None and "flat" in flat_err.lower()
