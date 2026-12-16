"""Verification tests confirming user-facing Streamlit pages expose zero backend/debug internals."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest
import requests

from src.core.config import AppSettings
from src.ui import app as ui_app
from src.ui.api_client import BackendApiError
from src.ui.theme import humanize_model_name, humanize_status, sanitize_error_message
from src.ui.views import PAGE_NAMES

FORBIDDEN_UI_TOKENS = (
    "127.0.0.1:8000",
    "http://",
    "Refresh Health Check",
    "API URL",
    "Environment:",
    "reproducibility_hash",
    "python_pi_cascade",
    "is_validated_emt",
    "backend_name",
    "backend_version",
    "simulation_id",
    "best_checkpoint_pt",
    "best_model.pt",
    "diagnostics_json",
    "HTTPConnectionPool",
    "WinError",
    "Traceback",
    "SQLite",
    "FastAPI",
    "uvicorn",
)


def _collect_rendered_text(at: Any) -> str:
    """Gather all user-visible text elements across main view and sidebar from Streamlit AppTest."""
    chunks: list[str] = []
    for attr in ("title", "header", "subheader", "markdown", "caption", "text", "info", "success", "warning", "error"):
        for item in getattr(at, attr, []):
            chunks.append(str(getattr(item, "value", "") or ""))
        for item in getattr(at.sidebar, attr, []):
            chunks.append(str(getattr(item, "value", "") or ""))

    for metric in getattr(at, "metric", []):
        chunks.append(f"{getattr(metric, 'label', '')}: {getattr(metric, 'value', '')}")

    for btn in list(getattr(at, "button", [])) + list(getattr(at.sidebar, "button", [])):
        chunks.append(str(getattr(btn, "label", "") or ""))

    for sel in list(getattr(at, "selectbox", [])) + list(getattr(at.sidebar, "selectbox", [])):
        chunks.append(str(getattr(sel, "label", "") or ""))
        chunks.extend(str(opt) for opt in getattr(sel, "options", []))

    for df_el in getattr(at, "dataframe", []):
        df_val = getattr(df_el, "value", None)
        if df_val is not None:
            chunks.append(df_val.to_string())

    return "\n".join(chunks)


def _assert_clean_ui(at: Any, context_label: str) -> None:
    """Assert zero st.json blocks, zero raw HTML code blocks, and zero forbidden backend leaks."""
    assert not at.exception, f"Unhandled UI exception on {context_label}: {at.exception}"
    assert len(getattr(at, "json", [])) == 0, f"Raw st.json block rendered on {context_label}"
    for md_el in list(getattr(at, "markdown", [])) + list(getattr(at.sidebar, "markdown", [])):
        val = str(getattr(md_el, "value", "") or "")
        assert "\n    <div" not in val and "\n\n    <div" not in val, (
            f"Indented HTML could render as a Markdown code block on {context_label}: {val[:120]}"
        )
    rendered = _collect_rendered_text(at)
    lowered = rendered.lower()
    for token in FORBIDDEN_UI_TOKENS:
        assert token.lower() not in lowered, f"Forbidden internal token '{token}' found in UI on {context_label}"


def _bridge_requests(api_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from urllib.parse import urlencode, urlparse

    class _Resp:
        def __init__(self, inner: Any) -> None:
            self.status_code = inner.status_code
            self.ok = 200 <= inner.status_code < 400
            self.reason = inner.reason_phrase
            self.text = inner.text
            self.content = inner.content
            self._inner = inner

        def json(self) -> Any:
            return self._inner.json()

    def _path(url: str, params: dict[str, Any] | None = None) -> str:
        parsed = urlparse(url)
        q = f"?{urlencode(params)}" if params else ""
        return f"{parsed.path}{q}"

    monkeypatch.setattr(requests, "get", lambda url, params=None, **_kw: _Resp(api_client.get(_path(url, params))))
    monkeypatch.setattr(requests, "post", lambda url, json=None, **_kw: _Resp(api_client.post(_path(url), json=json)))


def test_sanitization_and_presentation_helpers() -> None:
    """Verify error sanitization, model display names, and human status labels."""
    err = BackendApiError("Could not reach FastAPI backend at http://127.0.0.1:8000: WinError 10061")
    assert "127.0.0.1" not in err.user_message
    assert "WinError" not in err.user_message
    assert "FastAPI" not in err.user_message

    cleaned_path = sanitize_error_message(r"File C:\Users\test\data\waveforms.npz missing")
    assert "C:\\Users" not in cleaned_path
    assert "waveforms.npz" not in cleaned_path

    assert humanize_status("RUNNING")[0] == "Processing"
    assert humanize_status("COMPLETED")[0] == "Completed"
    assert humanize_status("FAILED")[0] == "Failed"
    assert humanize_model_name("full_cnn_bilstm_se_multitask") == "Multi-Task CNN-BiLSTM-SE"


@pytest.mark.integration
def test_sidebar_and_all_pages_expose_no_backend_internals(
    api_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify sidebar contents and every page output contain only user-friendly presentation."""
    from streamlit.testing.v1 import AppTest

    app_settings: AppSettings = api_client.app.state.settings  # type: ignore[union-attr]
    monkeypatch.setattr(app_settings.model, "experiments_dir", str(tmp_path / "ui_clean_exp"))
    _bridge_requests(api_client, monkeypatch)

    # Seed completed simulation, dataset generation, and fast 1-epoch trained checkpoint
    sim_resp = api_client.post(
        "/api/v1/simulation/submit",
        json={
            "operating_class": "LG",
            "fault_phases": ["A"],
            "fault_location_km": 4.2,
            "fault_resistance_ohm": 10.0,
            "persist_to_db": True,
            "run_async": False,
        },
    )
    assert sim_resp.status_code in (200, 202)
    gen_resp = api_client.post(
        "/api/v1/generation/jobs",
        json={
            "prompt": "Generate 6 underground cable fault samples with LG, LL, LLG, LLL, High-R and Healthy classes.",
            "dataset_name": "ui_audit_ds",
            "chunk_size": 6,
            "persist_to_db": True,
            "run_async": False,
        },
    )
    assert gen_resp.status_code == 202
    rel_dir = ui_app.PROJECT_ROOT / "data" / "processed" / "releases" / "reference_cable_60" / "v1.0.0"
    if rel_dir.exists():
        train_resp = api_client.post(
            "/api/v1/training/start",
            json={
                "release_dir": str(rel_dir.resolve()),
                "experiment_name": "ui_audit_dl",
                "epochs": 1,
                "batch_size": 12,
                "enable_tensorboard": False,
                "run_async": False,
            },
        )
        assert train_resp.status_code == 202

    at = AppTest.from_file(str(ui_app.PROJECT_ROOT / "src" / "ui" / "app.py"), default_timeout=25)
    at.run()

    # Sidebar must contain only the 4 navigation radio options (plus brand markdown) and zero buttons/URL/env
    assert len(at.sidebar.radio) == 1
    assert list(at.sidebar.radio[0].options) == PAGE_NAMES
    assert PAGE_NAMES == [
        "Dashboard",
        "Fault Detection & Localization",
        "Diagnosis History",
        "Reports",
    ]
    for removed in (
        "Dataset Validation",
        "Model Training",
        "Model Evaluation",
        "AI Dataset Generation",
        "Simulation Configuration",
        "Dataset Explorer",
    ):
        assert removed not in PAGE_NAMES
    assert len(at.sidebar.button) == 0
    _assert_clean_ui(at, "Dashboard (initial)")

    for page_name in PAGE_NAMES:
        at.sidebar.radio[0].set_value(page_name).run()
        _assert_clean_ui(at, page_name)

        if page_name == "Fault Detection & Localization":
            for btn in at.button:
                if "Run Fault Prediction" in (btn.label or ""):
                    btn.click().run()
                    _assert_clean_ui(at, f"{page_name} (Predicted)")
                    break

    # Verify Dashboard, Diagnosis History, and Reports remain clean after predictions exist
    for post_page in ("Dashboard", "Diagnosis History", "Reports"):
        at.sidebar.radio[0].set_value(post_page).run()
        _assert_clean_ui(at, f"{post_page} (Post-Prediction)")


@pytest.mark.smoke
def test_offline_backend_shows_only_friendly_errors_across_pages(
    test_settings: AppSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify every page handles unreachable backend cleanly with zero internal error leaks."""
    from streamlit.testing.v1 import AppTest

    def _raise_conn(*_args: Any, **_kwargs: Any) -> Any:
        raise requests.ConnectionError("HTTPConnectionPool(host='127.0.0.1', port=8000): WinError 10061")

    monkeypatch.setattr(requests, "get", _raise_conn)
    monkeypatch.setattr(requests, "post", _raise_conn)

    at = AppTest.from_file(str(ui_app.PROJECT_ROOT / "src" / "ui" / "app.py"), default_timeout=20)
    at.run()
    _assert_clean_ui(at, "Offline Dashboard")

    for page_name in PAGE_NAMES:
        at.sidebar.radio[0].set_value(page_name).run()
        _assert_clean_ui(at, f"Offline {page_name}")
