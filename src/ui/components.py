"""Reusable Streamlit UI components for headers, equal-height cards, charts, and tables."""

from __future__ import annotations

from html import escape
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.ui.theme import (
    BLUE_HIGHLIGHT,
    BORDER_COLOR,
    CYAN_ACCENT,
    ERROR_RED,
    PANEL_BG,
    PRIMARY_BG,
    SUCCESS_GREEN,
    TEAL_ACCENT,
    TEXT_PRIMARY,
    TEXT_SUPPORTING,
    WARNING_AMBER,
    compact_html,
    style_plotly_figure,
)

ACCENT_HEX_MAP: dict[str, str] = {
    "cyan": CYAN_ACCENT,
    "teal": TEAL_ACCENT,
    "blue": BLUE_HIGHLIGHT,
    "success": SUCCESS_GREEN,
    "warning": WARNING_AMBER,
    "error": ERROR_RED,
    "neutral": BORDER_COLOR,
}


def render_page_header(title: str, subtitle: str) -> None:
    """Render single consistent page title (`st.title`) and concise descriptive subtitle."""
    st.title(title)
    st.markdown(f'<p class="page-subtitle">{escape(subtitle)}</p>', unsafe_allow_html=True)


def render_section_header(title: str, subtitle: str | None = None) -> None:
    """Render consistent section divider with 20–24px heading and optional supporting text."""
    sub_html = f'<p class="section-block-sub">{escape(subtitle)}</p>' if subtitle else ""
    st.markdown(
        compact_html(
            f"""
            <div class="section-block-header">
              <h3 class="section-block-title">{escape(title)}</h3>
              {sub_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_metric_cards(cards: list[dict[str, Any]]) -> None:
    """Render an equal-height, responsive grid of dark-surface metric cards."""
    if not cards:
        return
    card_html: list[str] = ['<div class="metric-grid">']
    for item in cards:
        label = escape(str(item.get("label", "")))
        value = escape(str(item.get("value", "—")))
        sub = item.get("subtext")
        accent_key = str(item.get("accent", "neutral")).lower()
        accent_hex = ACCENT_HEX_MAP.get(accent_key, BORDER_COLOR)
        top_border = f"border-top: 2px solid {accent_hex};" if accent_key != "neutral" else ""
        sub_html = f'<div class="metric-card-sub">{escape(str(sub))}</div>' if sub else ""
        card_html.append(
            f'<div class="metric-card" style="{top_border}">'
            f'<div class="metric-card-label">{label}</div>'
            f'<div class="metric-card-value">{value}</div>'
            f"{sub_html}"
            "</div>"
        )
    card_html.append("</div>")
    st.markdown("".join(card_html), unsafe_allow_html=True)


def render_panel_card(title: str, body: str) -> None:
    """Render secondary panel container with consistent padding and border."""
    st.markdown(
        compact_html(
            f"""
            <div class="info-panel">
              <div class="info-panel-title">{escape(title)}</div>
              <div class="info-panel-body">{escape(body)}</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_table(
    rows: list[dict[str, Any]],
    *,
    height: int | None = None,
    empty_message: str = "No records available.",
) -> None:
    """Render dark-styled container dataframe with controlled height or empty notice."""
    if not rows:
        st.info(empty_message)
        return
    df = pd.DataFrame(rows)
    if height is not None:
        st.dataframe(df, use_container_width=True, hide_index=True, height=height)
    else:
        st.dataframe(df, use_container_width=True, hide_index=True)


def select_mapped_option(
    label: str,
    value_to_label: dict[Any, str],
    *,
    default_value: Any = None,
    container: Any = None,
) -> Any:
    """Render a selectbox using human-readable labels while returning the mapped internal value."""
    label_to_value: dict[str, Any] = {}
    for value, raw_label in value_to_label.items():
        candidate = str(raw_label)
        suffix = 2
        while candidate in label_to_value:
            candidate = f"{raw_label} ({suffix})"
            suffix += 1
        label_to_value[candidate] = value

    display_options = list(label_to_value.keys())
    default_idx = 0
    if default_value is not None:
        for idx, opt_label in enumerate(display_options):
            if label_to_value[opt_label] == default_value:
                default_idx = idx
                break

    host = container if container is not None else st
    chosen_label = host.selectbox(label, options=display_options, index=default_idx)
    return label_to_value[str(chosen_label)]


def build_waveform_figure(waveforms: dict[str, list[float]], title: str) -> go.Figure:
    """Build dark-themed stacked Plotly chart for three-phase voltages and currents."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.14,
        subplot_titles=("Three-Phase Voltages (V)", "Three-Phase Currents (A)"),
    )
    time_x = waveforms.get("time_s") or list(range(len(waveforms.get("Va", []))))
    voltage_specs = (
        ("Va", "Va – Phase A Voltage", CYAN_ACCENT),
        ("Vb", "Vb – Phase B Voltage", TEAL_ACCENT),
        ("Vc", "Vc – Phase C Voltage", BLUE_HIGHLIGHT),
    )
    current_specs = (
        ("Ia", "Ia – Phase A Current", WARNING_AMBER),
        ("Ib", "Ib – Phase B Current", SUCCESS_GREEN),
        ("Ic", "Ic – Phase C Current", "#A78BFA"),
    )
    for ch, trace_label, color in voltage_specs:
        if ch in waveforms:
            fig.add_trace(
                go.Scatter(x=time_x, y=waveforms[ch], mode="lines", name=trace_label, line={"color": color, "width": 1.8}),
                row=1,
                col=1,
            )
    for ch, trace_label, color in current_specs:
        if ch in waveforms:
            fig.add_trace(
                go.Scatter(x=time_x, y=waveforms[ch], mode="lines", name=trace_label, line={"color": color, "width": 1.8}),
                row=2,
                col=1,
            )
    style_plotly_figure(fig, height=520)
    fig.update_layout(
        title={"text": title, "x": 0.02, "xanchor": "left"},
        margin={"l": 54, "r": 24, "t": 72, "b": 46},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.03, "xanchor": "right", "x": 1.0},
    )
    fig.update_xaxes(title_text="Time (s) / Sample Index", row=2, col=1, gridcolor="#1E324B")
    fig.update_yaxes(title_text="Voltage (V)", row=1, col=1, gridcolor="#1E324B")
    fig.update_yaxes(title_text="Current (A)", row=2, col=1, gridcolor="#1E324B")
    return fig


def build_bar_chart(
    rows: list[dict[str, Any]],
    *,
    x: str,
    y: str,
    title: str,
    color_col: str | None = None,
    height: int = 330,
) -> go.Figure:
    """Build consistently styled dark-navy/cyan Plotly bar chart."""
    df = pd.DataFrame(rows)
    if color_col:
        fig = px.bar(df, x=x, y=y, color=color_col, barmode="group", title=title)
    else:
        fig = px.bar(
            df,
            x=x,
            y=y,
            title=title,
            color_discrete_sequence=[CYAN_ACCENT],
        )
    style_plotly_figure(fig, height=height)
    if not color_col:
        fig.update_layout(showlegend=False)
    else:
        fig.update_layout(legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0})
    return fig


def build_confusion_matrix_figure(cm: list[list[int]], labels: list[str], title: str) -> Any:
    """Render dark-navy and cyan/teal annotated confusion matrix heatmap via Matplotlib."""
    arr = np.asarray(cm, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    fig.patch.set_facecolor(PANEL_BG)
    ax.set_facecolor(PRIMARY_BG)
    im = ax.imshow(arr, cmap="PuBuGn")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors=TEXT_PRIMARY, labelsize=8)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8, color=TEXT_PRIMARY)
    ax.set_yticklabels(labels, fontsize=8, color=TEXT_PRIMARY)
    thresh = arr.max() / 2.0 if arr.size > 0 else 0.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j,
                i,
                str(int(arr[i, j])),
                ha="center",
                va="center",
                color=PRIMARY_BG if arr[i, j] > thresh else TEXT_PRIMARY,
                fontsize=9,
                fontweight="bold",
            )
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER_COLOR)
    ax.set_xlabel("Predicted Fault Class", color=TEXT_SUPPORTING, fontsize=9)
    ax.set_ylabel("Actual Fault Class", color=TEXT_SUPPORTING, fontsize=9)
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=11, pad=10)
    fig.tight_layout()
    return fig
