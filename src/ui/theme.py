"""Centralized 70-20-10 dark-navy theme tokens, CSS, Plotly dark theme, and sanitizers."""

from __future__ import annotations

import base64
from html import escape
import re
from typing import Any

import plotly.graph_objects as go
import streamlit as st

# ------------------------------------------------------------------------------
# Strict 70-20-10 Palette Tokens
# ------------------------------------------------------------------------------
# 70% Primary Background
PRIMARY_BG = "#0B1220"
SECONDARY_BG = "#111C2E"

# 20% Secondary Surfaces
CARD_BG = "#162438"
SIDEBAR_BG = "#101B2D"
PANEL_BG = "#142238"
BORDER_COLOR = "#263B55"

# 10% Selective Accents
CYAN_ACCENT = "#00C2D6"
TEAL_ACCENT = "#14B8A6"
BLUE_HIGHLIGHT = "#3B82F6"
SUCCESS_GREEN = "#22C55E"
WARNING_AMBER = "#F59E0B"
ERROR_RED = "#EF4444"

# Typography Colors
TEXT_PRIMARY = "#F1F5F9"
TEXT_BODY = "#CBD5E1"
TEXT_SUPPORTING = "#94A3B8"

# Backward-compatible aliases used in views/tests
NAVY_BG = PRIMARY_BG
NAVY_SURFACE = CARD_BG
NAVY_BORDER = BORDER_COLOR
CYAN_PRIMARY = CYAN_ACCENT
CYAN_LIGHT = CYAN_ACCENT
TEXT_MUTED = TEXT_SUPPORTING

_URL_PATTERN = re.compile(r"https?://\S+", re.IGNORECASE)
_WIN_PATH_PATTERN = re.compile(r"[A-Za-z]:\\[^\s'\")\]>]+")
_POSIX_PATH_PATTERN = re.compile(r"(?:(?<=^)|(?<=[\s'\"(]))/(?:[^/\s'\"()]+/){2,}[^\s'\"()]+")
_TRACE_NOISE_PATTERN = re.compile(
    r"(?:HTTPConnectionPool|HTTPSConnectionPool|Max retries exceeded|NewConnectionError|WinError \d+|Traceback \()",
    re.IGNORECASE,
)

STATUS_DISPLAY_MAP: dict[str, tuple[str, str]] = {
    "COMPLETED": ("Completed", "success"),
    "PASSED": ("Passed", "success"),
    "VALID": ("Valid", "success"),
    "HEALTHY": ("Healthy", "success"),
    "ONLINE": ("Operational", "success"),
    "ACTIVE": ("Active", "success"),
    "COMPLETED_WITH_WARNINGS": ("Completed (with Warnings)", "warning"),
    "AWAITING_INPUT": ("Input Needed", "warning"),
    "PAUSED": ("Paused", "warning"),
    "WARNING": ("Needs Attention", "warning"),
    "HIGH_R_DETECTED": ("High-Resistance Fault", "warning"),
    "RUNNING": ("Processing", "info"),
    "PENDING": ("Processing", "info"),
    "QUEUED": ("Processing", "info"),
    "NON_HIGH_R": ("Standard Impedance", "info"),
    "CANCELLING": ("Cancelling", "neutral"),
    "CANCELLED": ("Cancelled", "neutral"),
    "INACTIVE": ("Inactive", "neutral"),
    "FAILED": ("Failed", "error"),
    "FAULTED": ("Fault Detected", "error"),
    "REJECTED": ("Issues Found", "error"),
    "OFFLINE": ("Unavailable", "error"),
}

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "random_forest": "Random Forest Classifier",
    "svm": "Support Vector Machine",
    "rf_baseline": "Random Forest Classifier",
    "svm_baseline": "Support Vector Machine",
    "rf_svm_ensemble_baseline": "Random Forest + SVM",
    "1d_cnn": "1D Convolutional Network",
    "bilstm_only": "Bidirectional LSTM",
    "cnn_bilstm": "CNN-BiLSTM Hybrid",
    "cnn_bilstm_se": "CNN-BiLSTM + Attention",
    "cnn_bilstm_se_multitask": "Multi-Task CNN-BiLSTM-SE",
    "cnn_bilstm_se_7200": "CNN-BiLSTM-SE (Production Model)",
    "reference_cnn_bilstm_se_60": "CNN-BiLSTM-SE (Reference Baseline)",
    "full_cnn_bilstm_se_multitask": "Multi-Task CNN-BiLSTM-SE",
}

VALIDATION_CHECK_LABELS: dict[str, str] = {
    "tensor_dimensions_and_six_channels": "Six-Channel Waveform Dimensions",
    "sampling_frequency_consistency": "Sampling Frequency Consistency",
    "nan_and_infinity_detection": "Missing & Non-Finite Value Screening",
    "empty_or_flatline_corrupted_signal_detection": "Signal Integrity & Flatline Detection",
    "physical_voltage_current_bounds": "Physical Voltage & Current Bounds",
    "sample_id_and_label_consistency": "Sample-to-Label Alignment",
}

FIGURE_DISPLAY_TITLES: dict[str, str] = {
    "model_comparison_overview.png": "Model Accuracy & Localization Overview",
    "confusion_matrices_grid.png": "Confusion Matrices Across Evaluated Models",
    "prediction_vs_actual_distance.png": "Predicted vs. Actual Fault Distance",
    "distance_range_errors.png": "Localization Error Across Cable Distance Bands",
    "ablation_contributions.png": "Architecture Component Contribution Analysis",
}

STAGE_DISPLAY_MAP: dict[str, str] = {
    "queued": "Queued",
    "initializing": "Preparing",
    "parsing": "Interpreting Request",
    "planning": "Planning Scenarios",
    "simulating": "Running Simulations",
    "validating": "Validating Waveforms",
    "saving": "Saving Dataset",
    "completed": "Completed",
    "cancelled": "Cancelled",
    "failed": "Failed",
    "evaluating": "Evaluating Performance",
}

FAULT_CLASS_LABELS: dict[str, str] = {
    "LG": "LG (Line-to-Ground Fault)",
    "LL": "LL (Line-to-Line Fault)",
    "LLG": "LLG (Double-Line-to-Ground Fault)",
    "LLL": "LLL (Three-Phase Fault)",
    "HIGH_R": "HIGH_R (High-Resistance Fault)",
    "HEALTHY": "HEALTHY (Normal Operating Condition)",
}

# Monochrome SVG icon paths (16x16 stroke paths) matching the 4 navigation pages
_NAV_ICON_PATHS: tuple[str, ...] = (
    '<rect x="2" y="2" width="5" height="5" rx="1"/><rect x="9" y="2" width="5" height="5" rx="1"/><rect x="2" y="9" width="5" height="5" rx="1"/><rect x="9" y="9" width="5" height="5" rx="1"/>',
    '<path d="M1.5 8h3l1.8-4 2.7 8 2-4h3.5"/>',
    '<circle cx="8" cy="8" r="6"/><path d="M8 4.8V8l2.2 1.6"/>',
    '<path d="M4 2h5.5L13 5.5V14H4V2z"/><path d="M9.5 2v3.5H13M6 8.5h4.5M6 11h4.5"/>',
)


def compact_html(raw: str) -> str:
    """Strip blank lines and leading indentation so Markdown never turns HTML into code blocks."""
    return "".join(line.strip() for line in raw.splitlines() if line.strip())


def _nav_icon_css() -> str:
    """Build CSS rules adding crisp base64 SVG navigation icons per sidebar radio item."""
    rules: list[str] = []
    svg_ns = "http" + "://www.w3.org/2000/svg"
    for idx, inner_svg in enumerate(_NAV_ICON_PATHS, start=1):
        svg_doc = (
            f'<svg xmlns="{svg_ns}" viewBox="0 0 16 16" fill="none" stroke="black" '
            f'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">{inner_svg}</svg>'
        )
        encoded = base64.b64encode(svg_doc.encode("utf-8")).decode("ascii")
        data_uri = f"data:image/svg+xml;base64,{encoded}"
        rules.append(
            f'section[data-testid="stSidebar"] div[role="radiogroup"] label:nth-of-type({idx}) p::before '
            f'{{ -webkit-mask-image: url("{data_uri}"); mask-image: url("{data_uri}"); }}'
        )
    return "\n".join(rules)


def inject_custom_theme() -> None:
    """Inject centralized 70-20-10 dark-navy CSS, responsive grids, typography, and widgets."""
    nav_icons = _nav_icon_css()
    raw_style = f"""
        <style>
        /* --- Base Canvas (70% Primary Background) --- */
        html, body, .stApp {{
            background-color: {PRIMARY_BG};
            color: {TEXT_PRIMARY};
            font-size: 15px;
        }}
        .stApp * {{
            box-sizing: border-box;
        }}
        [data-testid="stHeader"] {{
            background-color: rgba(11, 18, 32, 0.85);
            backdrop-filter: blur(6px);
        }}
        [data-testid="stAppViewBlockContainer"], .block-container {{
            background-color: {PRIMARY_BG};
            padding: 3.75rem 2rem 2.75rem 2rem !important;
            max-width: 1380px !important;
            overflow-wrap: break-word;
        }}
        @media (max-width: 768px) {{
            [data-testid="stAppViewBlockContainer"], .block-container {{
                padding: 3.25rem 1rem 2rem 1rem !important;
            }}
        }}

        /* --- Typography Scale --- */
        .stApp h1 {{
            font-size: clamp(1.65rem, 2.2vw, 2rem) !important;
            font-weight: 700 !important;
            line-height: 1.25 !important;
            color: {TEXT_PRIMARY} !important;
            margin: 0 0 0.35rem 0 !important;
            overflow-wrap: break-word;
            word-break: normal;
        }}
        .stApp h2, .stApp h3, .stApp h4 {{
            font-size: clamp(1.2rem, 1.5vw, 1.38rem) !important;
            font-weight: 600 !important;
            line-height: 1.3 !important;
            color: {TEXT_PRIMARY} !important;
            margin: 0.75rem 0 0.5rem 0 !important;
        }}
        .stApp h5 {{
            font-size: 1rem !important;
            font-weight: 600 !important;
            color: {TEXT_PRIMARY} !important;
            margin: 0.5rem 0 0.35rem 0 !important;
        }}
        .stApp p, .stApp li {{
            font-size: 0.94rem;
            line-height: 1.5;
            color: {TEXT_BODY};
        }}
        [data-testid="stCaptionContainer"], .supporting-text {{
            font-size: 0.8125rem !important;
            line-height: 1.45 !important;
            color: {TEXT_SUPPORTING} !important;
        }}
        .page-subtitle {{
            font-size: 0.94rem;
            color: {TEXT_SUPPORTING};
            margin: 0.15rem 0 0.75rem 0;
            line-height: 1.45;
        }}
        .section-block-header {{
            margin: 1.35rem 0 0.65rem 0;
            padding-bottom: 0.4rem;
            border-bottom: 1px solid {BORDER_COLOR};
        }}
        .section-block-title {{
            font-size: 1.25rem;
            font-weight: 600;
            color: {TEXT_PRIMARY};
            margin: 0;
        }}
        .section-block-sub {{
            font-size: 0.8125rem;
            color: {TEXT_SUPPORTING};
            margin: 0.2rem 0 0 0;
        }}

        /* --- Sidebar Navigation (20% Secondary Surface + 10% Active Accent) --- */
        section[data-testid="stSidebar"] {{
            background-color: {SIDEBAR_BG} !important;
            border-right: 1px solid {BORDER_COLOR} !important;
        }}
        section[data-testid="stSidebar"] > div:first-child {{
            padding-top: 1rem;
        }}
        .brand-card {{
            background-color: {PANEL_BG};
            border: 1px solid {BORDER_COLOR};
            border-radius: 10px;
            padding: 14px;
            margin-bottom: 14px;
        }}
        .brand-row {{
            display: flex;
            align-items: center;
            gap: 11px;
        }}
        .brand-title {{
            font-size: 0.94rem;
            font-weight: 600;
            line-height: 1.3;
            color: {TEXT_PRIMARY};
        }}
        .brand-sub {{
            font-size: 0.75rem;
            color: {CYAN_ACCENT};
            margin-top: 2px;
            font-weight: 500;
        }}
        .sidebar-nav-label {{
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {TEXT_SUPPORTING};
            margin: 0 0 6px 4px;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 4px;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            width: 100%;
            min-height: 40px;
            padding: 7px 11px !important;
            margin: 0 !important;
            border-radius: 8px;
            border: 1px solid transparent;
            background-color: transparent;
            transition: background-color 0.14s ease, border-color 0.14s ease;
            align-items: center;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background-color: {CARD_BG};
            border-color: {BORDER_COLOR};
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {{
            display: none !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label p {{
            display: flex !important;
            align-items: center;
            gap: 10px;
            margin: 0 !important;
            font-size: 0.875rem !important;
            font-weight: 500 !important;
            color: {TEXT_BODY} !important;
            line-height: 1.3 !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label p::before {{
            content: "";
            display: inline-block;
            width: 16px;
            height: 16px;
            flex-shrink: 0;
            background-color: {TEXT_SUPPORTING};
            -webkit-mask-size: contain;
            mask-size: contain;
            -webkit-mask-repeat: no-repeat;
            mask-repeat: no-repeat;
            -webkit-mask-position: center;
            mask-position: center;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
            background-color: rgba(0, 194, 214, 0.12) !important;
            border: 1px solid rgba(0, 194, 214, 0.35) !important;
            border-left: 3px solid {CYAN_ACCENT} !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {{
            color: {TEXT_PRIMARY} !important;
            font-weight: 600 !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p::before {{
            background-color: {CYAN_ACCENT};
        }}
        {nav_icons}

        /* --- Responsive Equal-Height Metric Card Grid --- */
        .metric-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
            gap: 14px;
            margin: 10px 0 18px 0;
            width: 100%;
        }}
        .metric-card {{
            background-color: {CARD_BG};
            border: 1px solid {BORDER_COLOR};
            border-radius: 10px;
            padding: 15px 16px;
            min-height: 98px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            min-width: 0;
        }}
        .metric-card-label {{
            font-size: 0.8125rem;
            font-weight: 500;
            color: {TEXT_SUPPORTING};
            margin-bottom: 6px;
            line-height: 1.3;
        }}
        .metric-card-value {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {TEXT_PRIMARY};
            line-height: 1.2;
            font-variant-numeric: tabular-nums;
            overflow-wrap: break-word;
        }}
        .metric-card-sub {{
            font-size: 0.75rem;
            color: {TEXT_SUPPORTING};
            margin-top: 6px;
        }}

        /* --- Native Streamlit Metrics & Secondary Panels --- */
        div[data-testid="stMetric"] {{
            background-color: {CARD_BG};
            border: 1px solid {BORDER_COLOR};
            border-radius: 10px;
            padding: 14px 16px;
        }}
        div[data-testid="stMetricLabel"] p {{
            color: {TEXT_SUPPORTING} !important;
            font-size: 0.8125rem !important;
            font-weight: 500 !important;
        }}
        div[data-testid="stMetricValue"] {{
            color: {TEXT_PRIMARY} !important;
            font-weight: 700 !important;
            font-size: 1.5rem !important;
        }}
        .info-panel {{
            background-color: {PANEL_BG};
            border: 1px solid {BORDER_COLOR};
            border-radius: 10px;
            padding: 15px 16px;
            margin-bottom: 12px;
            height: 100%;
        }}
        .info-panel-title {{
            font-size: 0.9375rem;
            font-weight: 600;
            color: {TEXT_PRIMARY};
            margin-bottom: 6px;
        }}
        .info-panel-body {{
            font-size: 0.875rem;
            color: {TEXT_SUPPORTING};
            line-height: 1.48;
        }}

        /* --- Forms, Expanders & Tabs --- */
        [data-testid="stForm"], [data-testid="stExpander"] {{
            background-color: {SECONDARY_BG};
            border: 1px solid {BORDER_COLOR} !important;
            border-radius: 10px !important;
        }}
        [data-testid="stForm"] {{
            padding: 18px !important;
        }}
        [data-baseweb="tab-list"] {{
            gap: 6px;
            border-bottom: 1px solid {BORDER_COLOR};
            padding-bottom: 2px;
        }}
        [data-baseweb="tab"] {{
            background-color: {SECONDARY_BG} !important;
            border: 1px solid {BORDER_COLOR} !important;
            border-radius: 8px 8px 0 0 !important;
            color: {TEXT_BODY} !important;
            padding: 8px 14px !important;
        }}
        [data-baseweb="tab"][aria-selected="true"] {{
            background-color: {CARD_BG} !important;
            border-color: {CYAN_ACCENT} !important;
            color: {TEXT_PRIMARY} !important;
        }}

        /* --- Buttons (10% Accent for Primary, Dark Surface for Secondary) --- */
        .stButton > button,
        div[data-testid="stFormSubmitButton"] > button,
        [data-testid="stDownloadButton"] > button {{
            min-height: 40px;
            border-radius: 8px;
            font-size: 0.875rem;
            font-weight: 600;
            padding: 0.45rem 1rem;
            transition: background-color 0.14s ease, border-color 0.14s ease;
        }}
        button[kind="primary"],
        div[data-testid="stFormSubmitButton"] > button[kind="primary"],
        div[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"] {{
            background-color: {CYAN_ACCENT} !important;
            color: {PRIMARY_BG} !important;
            border: 1px solid {CYAN_ACCENT} !important;
        }}
        button[kind="primary"]:hover,
        div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover,
        div[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"]:hover {{
            background-color: {TEAL_ACCENT} !important;
            border-color: {TEAL_ACCENT} !important;
            color: {PRIMARY_BG} !important;
        }}
        button[kind="secondary"],
        div[data-testid="stFormSubmitButton"] > button[kind="secondary"],
        [data-testid="stDownloadButton"] > button {{
            background-color: {CARD_BG} !important;
            color: {TEXT_PRIMARY} !important;
            border: 1px solid {BORDER_COLOR} !important;
        }}
        button[kind="secondary"]:hover,
        div[data-testid="stFormSubmitButton"] > button[kind="secondary"]:hover,
        [data-testid="stDownloadButton"] > button:hover {{
            background-color: {PANEL_BG} !important;
            border-color: {CYAN_ACCENT} !important;
            color: {TEXT_PRIMARY} !important;
        }}
        button:disabled {{
            opacity: 0.45 !important;
            cursor: not-allowed !important;
        }}

        /* --- Status Badges --- */
        .status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.8125rem;
            font-weight: 600;
            line-height: 1.3;
            margin: 4px 0;
        }}
        .status-success {{
            background-color: rgba(34, 197, 94, 0.14);
            color: #4ADE80;
            border: 1px solid rgba(34, 197, 94, 0.40);
        }}
        .status-info {{
            background-color: rgba(0, 194, 214, 0.14);
            color: #67E8F9;
            border: 1px solid rgba(0, 194, 214, 0.40);
        }}
        .status-warning {{
            background-color: rgba(245, 158, 11, 0.14);
            color: #FCD34D;
            border: 1px solid rgba(245, 158, 11, 0.40);
        }}
        .status-error {{
            background-color: rgba(239, 68, 68, 0.14);
            color: #FCA5A5;
            border: 1px solid rgba(239, 68, 68, 0.40);
        }}
        .status-neutral {{
            background-color: rgba(148, 163, 184, 0.14);
            color: {TEXT_BODY};
            border: 1px solid rgba(148, 163, 184, 0.32);
        }}

        /* --- Controlled DataFrames & Charts --- */
        [data-testid="stDataFrame"] {{
            border: 1px solid {BORDER_COLOR};
            border-radius: 10px;
            overflow: hidden;
            max-width: 100%;
        }}
        [data-testid="stPlotlyChart"] {{
            background-color: {PANEL_BG};
            border: 1px solid {BORDER_COLOR};
            border-radius: 10px;
            padding: 6px;
            max-width: 100%;
            overflow: hidden;
        }}
        .log-panel {{
            background-color: {SECONDARY_BG};
            border: 1px solid {BORDER_COLOR};
            border-radius: 10px;
            padding: 12px 14px;
            max-height: 260px;
            overflow-y: auto;
            font-size: 0.84rem;
            color: {TEXT_BODY};
            line-height: 1.55;
        }}
        </style>
        """
    clean_style = "\n".join(line.strip() for line in raw_style.splitlines() if line.strip())
    st.markdown(clean_style, unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    """Render clean vector emblem, project name, and subtitle inside the sidebar."""
    st.markdown(
        compact_html(
            f"""
            <div class="brand-card">
              <div class="brand-row">
                <svg width="36" height="36" viewBox="0 0 36 36" fill="none">
                  <rect width="36" height="36" rx="9" fill="{SECONDARY_BG}" stroke="{CYAN_ACCENT}" stroke-opacity="0.55"/>
                  <path d="M19.5 7L11 19.5H17.5L15.8 29L25 16H18.5L19.5 7Z" fill="{CYAN_ACCENT}"/>
                </svg>
                <div>
                  <div class="brand-title">Smart Underground Cable Fault Detection</div>
                  <div class="brand-sub">AI Fault Detection &amp; Localization</div>
                </div>
              </div>
            </div>
            <div class="sidebar-nav-label">Navigation</div>
            """
        ),
        unsafe_allow_html=True,
    )


def humanize_status(raw_status: str | None) -> tuple[str, str]:
    """Map internal status codes to readable labels and visual badge variants."""
    key = str(raw_status or "").strip().upper()
    if key in STATUS_DISPLAY_MAP:
        return STATUS_DISPLAY_MAP[key]
    label = key.replace("_", " ").title() if key else "Unknown"
    return label, "neutral"


def render_status_badge(raw_status: str | None, *, prefix: str = "") -> None:
    """Render a styled status badge pill in the active container."""
    label, variant = humanize_status(raw_status)
    text = f"{prefix}{label}" if prefix else label
    st.markdown(f'<span class="status-pill status-{variant}">● {escape(text)}</span>', unsafe_allow_html=True)


def humanize_model_name(name: str | None) -> str:
    """Convert internal architecture/model keys into clear researcher-facing labels."""
    raw = str(name or "").strip()
    if not raw:
        return "Unnamed Model"
    if raw in MODEL_DISPLAY_NAMES:
        return MODEL_DISPLAY_NAMES[raw]
    if raw.lower().endswith(".pt") or "\\" in raw or "/" in raw:
        stem = raw.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
        return stem.replace("_", " ").title()
    return raw.replace("_", " ") if raw.islower() and "_" in raw else raw


def humanize_check_name(check: str) -> str:
    """Convert internal dataset validator check identifiers into clear labels."""
    return VALIDATION_CHECK_LABELS.get(check, check.replace("_", " ").title())


def humanize_stage(stage: str | None) -> str:
    """Convert internal pipeline stage names into concise progress descriptions."""
    raw = str(stage or "").strip()
    if not raw:
        return "Pending"
    lowered = raw.lower()
    if lowered in STAGE_DISPLAY_MAP:
        return STAGE_DISPLAY_MAP[lowered]
    if lowered.startswith("epoch_"):
        return f"Training ({raw.replace('_', ' ').title()})"
    return raw.replace("_", " ").capitalize()


def humanize_fault_class(label: str | None) -> str:
    """Convert fault class codes into readable labels."""
    key = str(label or "").strip().upper()
    return FAULT_CLASS_LABELS.get(key, key or "Unknown")


def style_plotly_figure(fig: go.Figure, *, height: int = 340) -> go.Figure:
    """Apply consistent 70-20-10 dark navy Plotly chart styling with non-overlapping margins."""
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor=PANEL_BG,
        plot_bgcolor=PRIMARY_BG,
        font={"color": TEXT_PRIMARY, "family": "sans-serif", "size": 12},
        title={"font": {"color": TEXT_PRIMARY, "size": 15}, "x": 0.02, "xanchor": "left"},
        colorway=[CYAN_ACCENT, TEAL_ACCENT, BLUE_HIGHLIGHT, WARNING_AMBER, SUCCESS_GREEN, ERROR_RED],
        margin={"l": 50, "r": 22, "t": 54, "b": 44},
        xaxis={"gridcolor": "#1E324B", "zerolinecolor": BORDER_COLOR, "automargin": True},
        yaxis={"gridcolor": "#1E324B", "zerolinecolor": BORDER_COLOR, "automargin": True},
        legend={
            "bgcolor": "rgba(11, 18, 32, 0.72)",
            "bordercolor": BORDER_COLOR,
            "borderwidth": 1,
            "font": {"color": TEXT_BODY, "size": 11},
        },
    )
    return fig


def sanitize_error_message(
    message: str | None,
    *,
    fallback: str = "An unexpected error occurred while processing the request.",
) -> str:
    """Strip URLs, file paths, network traces, and debug jargon from user-facing messages."""
    text = str(message or "").strip()
    if not text:
        return fallback
    if _TRACE_NOISE_PATTERN.search(text) or "could not reach fastapi backend" in text.lower():
        return "The analysis service is currently unreachable. Please make sure the application server is running and try again."

    cleaned = _URL_PATTERN.sub("the service", text)
    cleaned = _WIN_PATH_PATTERN.sub("selected resource", cleaned)
    cleaned = _POSIX_PATH_PATTERN.sub("selected resource", cleaned)
    cleaned = re.sub(r"^HTTP\s+\d{3}:\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned or fallback
