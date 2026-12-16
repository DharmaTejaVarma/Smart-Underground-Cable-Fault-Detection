"""Streamlit dashboard entry point for Underground Cable Fault Detection & Localization."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Ensure project root is importable when launched via `streamlit run src/ui/app.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import requests  # noqa: E402
import streamlit as st  # noqa: E402

from src.core.config import AppSettings, get_settings  # noqa: E402
from src.core.logging import get_logger, setup_logging  # noqa: E402
from src.db.repositories import (  # noqa: E402
    CableProfileRepository,
    DatasetRecordRepository,
    FaultPredictionRepository,
    ModelArtifactRepository,
    SimulationRunRepository,
)
from src.db.session import (  # noqa: E402
    database_health_check,
    get_engine,
    get_session_factory,
    init_db,
    seed_default_cable_profile,
    session_scope,
)
from src.ui.api_client import BackendApiClient  # noqa: E402
from src.ui.theme import inject_custom_theme, render_sidebar_brand  # noqa: E402
from src.ui.views import (  # noqa: E402
    PAGE_NAMES,
    render_dashboard_page,
    render_diagnosis_history_page,
    render_fault_detection_page,
    render_reports_page,
)

logger = get_logger("ui.app")


def build_phase_roadmap() -> list[dict[str, str]]:
    """Return internal project architecture summary metadata."""
    return [
        {
            "Phase": "Phase 1",
            "Scope": "Project Initialization, Config, Logging, Storage & Application Foundation",
            "Status": "Active / Ready",
        },
        {
            "Phase": "Phase 2",
            "Scope": "Electrical Cable Simulation Engine",
            "Status": "Active / Ready",
        },
        {
            "Phase": "Phase 3",
            "Scope": "Synthetic Fault Scenario Generator & Batch Pipeline",
            "Status": "Active / Ready",
        },
        {
            "Phase": "Phase 4",
            "Scope": "Automated Synthetic Dataset Generation & Resumable Pipeline",
            "Status": "Active / Ready",
        },
        {
            "Phase": "Phase 5",
            "Scope": "Waveform Preprocessing, Validation & Normalization",
            "Status": "Active / Ready",
        },
        {
            "Phase": "Phase 6",
            "Scope": "Dataset Management, Splitting, Balancing & Export",
            "Status": "Active / Ready",
        },
        {
            "Phase": "Phase 7",
            "Scope": "Traditional Machine-Learning Baselines",
            "Status": "Active / Ready",
        },
        {
            "Phase": "Phase 8",
            "Scope": "Multi-Task Deep Learning Architecture",
            "Status": "Active / Ready",
        },
        {
            "Phase": "Phase 9",
            "Scope": "Multi-Task Training, Tuning, Evaluation & Fault Prediction",
            "Status": "Active / Ready",
        },
        {
            "Phase": "Phase 10",
            "Scope": "Scientific Model Comparison & Ablation Reporting",
            "Status": "Active / Ready",
        },
        {
            "Phase": "Phase 11",
            "Scope": "Integrated Analytical Dashboard",
            "Status": "Active / Ready",
        },
    ]


def fetch_api_health(api_base_url: str, timeout_sec: float = 2.0) -> dict[str, Any]:
    """Check service readiness internally without surfacing technical URLs or traces to the UI."""
    url = f"{api_base_url.rstrip('/')}/health/ready"
    try:
        response = requests.get(url, timeout=timeout_sec)
        payload = response.json()
        return {
            "reachable": response.status_code == 200,
            "status_code": response.status_code,
            "payload": payload,
        }
    except requests.RequestException as exc:
        logger.debug("Service readiness check failed: %s", exc)
        return {
            "reachable": False,
            "status_code": None,
            "error": str(exc),
        }


def bootstrap_local_database(settings: AppSettings) -> dict[str, Any]:
    """Initialize local metadata store, seed default profile if empty, and collect summary counts."""
    engine = get_engine(settings)
    session_factory = get_session_factory(settings)
    init_db(engine)
    with session_scope(session_factory) as session:
        seed_default_cable_profile(session, settings)
        counts = {
            "cable_profiles": CableProfileRepository(session).count(),
            "simulation_runs": SimulationRunRepository(session).count(),
            "dataset_records": DatasetRecordRepository(session).count(),
            "model_artifacts": ModelArtifactRepository(session).count(),
            "fault_prediction_logs": FaultPredictionRepository(session).count(),
        }
        m_repo = ModelArtifactRepository(session)
        prod_art = m_repo.get_production_model()
        if prod_art is None:
            all_arts = m_repo.list_all()
            prod_art = max(all_arts, key=lambda a: a.created_at) if all_arts else None
        current_model = (
            {
                "name": prod_art.name,
                "version": prod_art.version,
                "architecture": prod_art.architecture,
                "is_production": bool(prod_art.is_production),
            }
            if prod_art is not None
            else None
        )
        profiles = [
            {
                "ID": item.id,
                "Name": item.name,
                "Type": item.cable_type,
                "Voltage (kV)": item.rated_voltage_kv,
                "Frequency (Hz)": item.nominal_frequency_hz,
                "Length (km)": item.length_km,
                "Conductor": item.conductor_material,
                "R (ohm/km)": item.resistance_ohm_per_km,
                "L (mH/km)": item.inductance_mh_per_km,
                "C (uF/km)": item.capacitance_uf_per_km,
                "Active": item.is_active,
            }
            for item in CableProfileRepository(session).list_all()
        ]
    db_health = database_health_check(engine)
    return {
        "health": db_health,
        "counts": counts,
        "profiles": profiles,
        "current_model": current_model,
    }


def main() -> None:
    """Run the four-module Streamlit cable fault diagnosis application."""
    settings = get_settings()
    setup_logging(settings.logging, project_root=settings.project_root)

    st.set_page_config(
        page_title=settings.ui.page_title,
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_theme()

    with st.sidebar:
        render_sidebar_brand()
        page = st.radio("Navigation", options=PAGE_NAMES, label_visibility="collapsed")

    db_summary = bootstrap_local_database(settings)
    api_status = fetch_api_health(settings.ui.api_base_url)
    client = BackendApiClient(settings.ui.api_base_url)

    if page == "Dashboard":
        render_dashboard_page(settings, db_summary, api_status, client)
    elif page == "Fault Detection & Localization":
        render_fault_detection_page(client)
    elif page == "Diagnosis History":
        render_diagnosis_history_page(client)
    else:
        render_reports_page(client, db_summary)


if __name__ == "__main__":
    main()
