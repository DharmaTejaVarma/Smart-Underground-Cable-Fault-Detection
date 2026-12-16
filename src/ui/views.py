"""Focused Streamlit views for cable fault detection, localization, history, and reporting."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.core.config import AppSettings, get_settings
from src.dataset.dataset_schema import load_generated_dataset
from src.dataset.loader import DatasetLoader
from src.models.deep_learning.train import resolve_split_dir
from src.simulation.base import CHANNEL_NAMES
from src.ui.api_client import BackendApiClient, BackendApiError
from src.ui.components import (
    build_bar_chart,
    build_waveform_figure,
    render_metric_cards,
    render_page_header,
    render_section_header,
    render_table,
    select_mapped_option,
)
from src.ui.theme import (
    humanize_fault_class,
    humanize_model_name,
    render_status_badge,
)

PAGE_NAMES: list[str] = [
    "Dashboard",
    "Fault Detection & Localization",
    "Diagnosis History",
    "Reports",
]

FAULT_CLASS_ORDER: tuple[str, ...] = ("LG", "LL", "LLG", "LLL", "HIGH_R", "HEALTHY")

FAULT_CLASS_DESCRIPTIONS: dict[str, str] = {
    "LG": "Line-to-Ground Fault",
    "LL": "Line-to-Line Fault",
    "LLG": "Double-Line-to-Ground Fault",
    "LLL": "Three-Phase Fault",
    "HIGH_R": "High-Resistance Fault",
    "HEALTHY": "Normal Operating Condition",
}

_WAVEFORM_CACHE_KEY = "diagnosis_waveform_cache"
_LAST_PRED_KEY = "last_diagnosis_result"
_PROJECT_TITLE = "Smart Underground Cable Fault Detection and Localization"


# ------------------------------------------------------------------------------
# Shared Formatting & Presentation Helpers
# ------------------------------------------------------------------------------
def _format_timestamp(raw: Any) -> str:
    """Format ISO timestamps cleanly without sub-second clutter."""
    if not raw:
        return "—"
    return str(raw).strip()[:19].replace("T", " ")


def _format_location_label(
    fault_class: str | None,
    distance_km: Any,
    *,
    is_healthy: bool | None = None,
    precision: int = 2,
) -> str:
    """Format fault distance in km or state explicitly when no fault exists."""
    norm_cls = str(fault_class or "").strip().upper()
    if norm_cls == "HEALTHY" or is_healthy is True or distance_km is None:
        return "No fault location applicable"
    try:
        val = float(distance_km)
    except (TypeError, ValueError):
        return "No fault location applicable"
    if np.isnan(val):
        return "No fault location applicable"
    return f"{val:.{precision}f} km"


def _format_high_r_label(is_high_r: Any) -> str:
    """Return consistent user-facing High-Resistance detection text."""
    return "High-Resistance Detected" if bool(is_high_r) else "High-Resistance Not Detected"


def _format_cable_health_label(fault_class: str | None, is_healthy: Any = None) -> str:
    """Return exact HEALTHY / FAULTY cable health text."""
    if is_healthy is not None:
        return "HEALTHY" if bool(is_healthy) else "FAULTY"
    return "HEALTHY" if str(fault_class or "").strip().upper() == "HEALTHY" else "FAULTY"


def _format_prediction_id(row: dict[str, Any]) -> str:
    """Derive a clean Prediction ID without exposing internal database artifacts."""
    req_id = str(row.get("request_uuid") or "").strip()
    if req_id:
        return req_id
    if row.get("id") is not None:
        return f"PD-{int(row['id']):04d}"
    return "—"


def _extract_diag(row: dict[str, Any]) -> dict[str, Any]:
    """Safely extract diagnostic metadata dictionary from a history record."""
    raw = row.get("diagnostics_json")
    return raw if isinstance(raw, dict) else {}


def _extract_sample_id(row: dict[str, Any]) -> str:
    """Extract sample or uploaded file reference from a saved diagnosis record."""
    diag = _extract_diag(row)
    val = str(diag.get("sample_id") or row.get("sample_id") or "").strip()
    return val or "Waveform Input"


def _normalize_is_healthy(row: dict[str, Any]) -> bool:
    """Resolve boolean cable health status consistently from class or record."""
    diag = _extract_diag(row)
    if "is_healthy" in diag and diag["is_healthy"] is not None:
        return bool(diag["is_healthy"])
    return str(row.get("predicted_fault_type") or "").strip().upper() == "HEALTHY"


def _normalize_is_high_r(row: dict[str, Any]) -> bool:
    """Resolve boolean High-R status consistently from class or record."""
    diag = _extract_diag(row)
    if "is_high_r" in diag and diag["is_high_r"] is not None:
        return bool(diag["is_high_r"])
    return str(row.get("predicted_fault_type") or "").strip().upper() == "HIGH_R"


def _resolve_model_display(
    row: dict[str, Any],
    db_summary: dict[str, Any] | None = None,
    artifacts: list[dict[str, Any]] | None = None,
) -> str:
    """Build a human-friendly model name and version without exposing disk paths."""
    diag = _extract_diag(row)
    name = str(diag.get("model_name") or "").strip()
    version = str(diag.get("model_version") or "").strip()

    art_id = row.get("model_artifact_id")
    if (not name or not version) and artifacts and art_id is not None:
        for art in artifacts:
            if art.get("id") == art_id:
                name = name or str(art.get("name") or "")
                version = version or str(art.get("version") or "")
                break

    if (not name or not version) and db_summary:
        cur = db_summary.get("current_model") or {}
        name = name or str(cur.get("name") or "")
        version = version or str(cur.get("version") or "")

    clean_name = humanize_model_name(name) if name else "Multi-Task CNN-BiLSTM-SE"
    return f"{clean_name} ({version})" if version else clean_name


def _derive_checkpoint_label(item: dict[str, Any], index: int, *, is_production: bool = False) -> str:
    """Generate a readable trained model label without disk paths or filenames."""
    raw_name = str(item.get("name") or item.get("experiment_name") or "").strip()
    if raw_name:
        base = humanize_model_name(raw_name)
    else:
        path_str = str(item.get("checkpoint_path") or "").replace("\\", "/")
        parts = [p for p in path_str.split("/") if p]
        candidate = (
            parts[-3]
            if len(parts) >= 3 and parts[-2] == "checkpoints"
            else (parts[-1] if parts else "Trained Model")
        )
        clean = candidate.rsplit(".", 1)[0].replace("_", " ").strip()
        if clean.lower() in {"best model", "best", "model", "checkpoint"} and len(parts) >= 2:
            clean = parts[-2].replace("_", " ")
        base = clean or "Trained Model"
    suffix = " — Active Production" if is_production else ""
    return f"{index}. {base}{suffix}"


def _order_checkpoints_production_first(
    ckpt_data: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, bool]]:
    """Order available model checkpoints with the active production artifact first."""
    pt_files = [
        item
        for item in ckpt_data.get("pytorch_checkpoint_files", [])
        if not any(part.startswith("_") for part in Path(str(item.get("checkpoint_path") or "")).parts)
    ]
    artifacts = list(ckpt_data.get("sqlite_model_artifacts", []))
    prod_paths = {
        str(a.get("artifact_path") or "").replace("\\", "/").lower()
        for a in artifacts
        if a.get("is_production")
    }
    prod_flags: dict[str, bool] = {}
    for item in pt_files:
        norm = str(item.get("checkpoint_path") or "").replace("\\", "/").lower()
        prod_flags[str(item.get("checkpoint_path") or "")] = norm in prod_paths

    pt_files.sort(
        key=lambda item: (
            0 if prod_flags.get(str(item.get("checkpoint_path") or ""), False) else 1,
            str(item.get("experiment_name") or ""),
        )
    )
    return pt_files, prod_flags


def _build_history_table_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert raw history records into uniform user-facing table rows."""
    rows: list[dict[str, Any]] = []
    for rec in records:
        fault_cls = str(rec.get("predicted_fault_type") or "UNKNOWN").upper()
        is_healthy = _normalize_is_healthy(rec)
        is_high_r = _normalize_is_high_r(rec)
        rows.append(
            {
                "Prediction ID": _format_prediction_id(rec),
                "Sample ID": _extract_sample_id(rec),
                "Fault Class": fault_cls,
                "Estimated Fault Location": _format_location_label(
                    fault_cls,
                    rec.get("predicted_distance_km"),
                    is_healthy=is_healthy,
                ),
                "High-R Status": _format_high_r_label(is_high_r),
                "Cable Health": _format_cable_health_label(fault_cls, is_healthy),
                "Date & Time": _format_timestamp(rec.get("created_at")),
            }
        )
    return rows


# ------------------------------------------------------------------------------
# Local Dataset Metadata & Sample Loaders (Read-Only, Internal Paths Hidden)
# ------------------------------------------------------------------------------
def _get_offline_datasets_root() -> Path:
    """Resolve the local datasets root directory."""
    return get_settings().resolve_path("datasets")


def _load_offline_dataset_summary() -> dict[str, Any]:
    """Read dataset class counts and totals from stored metadata without exposing paths."""
    ds_root = _get_offline_datasets_root()
    val_report_path = ds_root / "validation" / "validation_report.json"
    manifest_path = ds_root / "metadata" / "dataset_manifest.json"
    class_dist_path = ds_root / "metadata" / "class_distribution.csv"

    summary: dict[str, Any] = {
        "available": False,
        "class_distribution": {},
        "total_samples": 0,
    }

    if val_report_path.exists():
        try:
            rep = json.loads(val_report_path.read_text(encoding="utf-8"))
            summary["available"] = True
            summary["total_samples"] = int(rep.get("accepted_samples", 0))
            if isinstance(rep.get("sample_counts_by_class"), dict):
                summary["class_distribution"] = {
                    str(k): int(v) for k, v in rep["sample_counts_by_class"].items()
                }
        except Exception:
            pass

    if manifest_path.exists():
        try:
            man = json.loads(manifest_path.read_text(encoding="utf-8"))
            summary["available"] = True
            if not summary["class_distribution"] and isinstance(man.get("class_counts"), dict):
                summary["class_distribution"] = {
                    str(k): int(v) for k, v in man["class_counts"].items()
                }
            if not summary["total_samples"]:
                summary["total_samples"] = int(
                    man.get("total_accepted_samples", sum(summary["class_distribution"].values()))
                )
        except Exception:
            pass

    if class_dist_path.exists() and not summary["class_distribution"]:
        try:
            df_cd = pd.read_csv(class_dist_path)
            cnt_col = (
                "sample_count"
                if "sample_count" in df_cd.columns
                else ("count" if "count" in df_cd.columns else None)
            )
            if "operating_class" in df_cd.columns and cnt_col is not None:
                summary["class_distribution"] = {
                    str(r["operating_class"]): int(r[cnt_col]) for _, r in df_cd.iterrows()
                }
                summary["total_samples"] = sum(summary["class_distribution"].values())
                summary["available"] = True
        except Exception:
            pass

    return summary


def _extract_class_counts(stats: dict[str, Any]) -> dict[str, int]:
    """Normalize class distribution mappings from backend dataset statistics."""
    raw = stats.get("operating_class_counts") or stats.get("class_distribution") or {}
    if isinstance(raw, dict):
        return {str(k): int(v) for k, v in raw.items()}
    return {}


def _select_balanced_test_indices(df: pd.DataFrame, *, per_class: int = 10) -> list[int]:
    """Select balanced held-out test indices across all six operating classes."""
    picked: list[int] = []
    if "operating_class" not in df.columns:
        return list(range(min(len(df), 60)))

    seen: set[int] = set()
    for cls in FAULT_CLASS_ORDER:
        matches = df.index[df["operating_class"].astype(str).str.upper() == cls].tolist()
        for idx in matches[:per_class]:
            int_idx = int(idx)
            if int_idx not in seen:
                picked.append(int_idx)
                seen.add(int_idx)

    if len(picked) < min(len(df), 60):
        for idx in range(len(df)):
            if idx not in seen:
                picked.append(idx)
                seen.add(idx)
            if len(picked) >= 60:
                break
    return picked


def _load_test_sample_catalog(
    client: BackendApiClient,
) -> tuple[pd.DataFrame | None, np.ndarray | None, float]:
    """Load balanced stored test waveforms without leaking internal paths."""
    proc_test_dir = _get_offline_datasets_root() / "processed" / "test"
    candidates: list[Path] = []
    if proc_test_dir.exists():
        candidates.append(proc_test_dir)

    try:
        catalog = client.list_datasets()
        for rel in catalog.get("versioned_releases", []):
            rel_dir = Path(str(rel.get("release_dir") or ""))
            sp_dir = resolve_split_dir(rel_dir, "test")
            if sp_dir.exists() and sp_dir not in candidates:
                candidates.append(sp_dir)
        for rec in catalog.get("sqlite_records", []):
            rec_path = Path(str(rec.get("file_path") or ""))
            if rec_path.exists() and rec_path.suffix.lower() == ".npz":
                loaded = load_generated_dataset(rec_path)
                df_reset = loaded.manifest_df.reset_index(drop=True)
                idxs = _select_balanced_test_indices(df_reset)
                if idxs:
                    return (
                        df_reset.iloc[idxs].reset_index(drop=True),
                        np.asarray(loaded.X_raw[idxs], dtype=np.float32),
                        float(loaded.sampling_rate_hz),
                    )
    except BackendApiError:
        pass

    for split_dir in candidates:
        try:
            bundle = DatasetLoader().load_raw(split_dir)
            arr = bundle.X_raw if bundle.X_raw is not None else bundle.X_processed
            if arr is not None and len(arr) > 0:
                df_reset = bundle.manifest_df.reset_index(drop=True)
                idxs = _select_balanced_test_indices(df_reset)
                return (
                    df_reset.iloc[idxs].reset_index(drop=True),
                    np.asarray(arr[idxs], dtype=np.float32),
                    float(bundle.sampling_rate_hz),
                )
        except Exception:
            continue

    return None, None, 50000.0


# ------------------------------------------------------------------------------
# Waveform Upload Validation & Caching Helpers
# ------------------------------------------------------------------------------
def _parse_and_validate_uploaded_waveform(
    raw_bytes: bytes,
    filename: str,
) -> tuple[np.ndarray | None, str | None]:
    """Validate uploaded .npy or .csv waveform matrix against 6-channel requirements."""
    if not raw_bytes:
        return None, "The uploaded file is empty."

    lower_name = filename.lower()
    try:
        if lower_name.endswith(".npy"):
            loaded = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
            if isinstance(loaded, np.lib.npyio.NpzFile):
                return None, "Archive files are not supported here. Upload a single 2D .npy array or .csv file."
            arr = np.asarray(loaded, dtype=np.float32)
        elif lower_name.endswith(".csv"):
            df_in = pd.read_csv(io.BytesIO(raw_bytes))
            if df_in.empty:
                return None, "The uploaded CSV file contains zero data rows."
            named_cols = [c for c in CHANNEL_NAMES if c in df_in.columns]
            if len(named_cols) == len(CHANNEL_NAMES):
                arr = df_in[list(CHANNEL_NAMES)].to_numpy(dtype=np.float32)
            elif len(named_cols) > 0:
                missing = [c for c in CHANNEL_NAMES if c not in df_in.columns]
                return (
                    None,
                    f"CSV is missing required channel columns: {', '.join(missing)}. "
                    f"Expected all six channels in order: {', '.join(CHANNEL_NAMES)}.",
                )
            elif df_in.shape[1] == len(CHANNEL_NAMES):
                arr = df_in.to_numpy(dtype=np.float32)
            else:
                return (
                    None,
                    f"CSV must contain 6 waveform columns ({', '.join(CHANNEL_NAMES)}), found {df_in.shape[1]}.",
                )
        else:
            return None, "Unsupported file format. Please upload a .npy or .csv waveform file."
    except ValueError:
        return None, "Uploaded waveform contains non-numeric or malformed values."
    except Exception:
        return None, "Could not parse the uploaded waveform file. Check that it is valid .npy or .csv."

    if arr.ndim != 2:
        return None, f"Expected a 2D waveform array with 6 channels, got {arr.ndim}D data."

    # Normalize (6, T) -> (T, 6) when unambiguous
    if arr.shape[1] != 6 and arr.shape[0] == 6:
        arr = arr.T.copy()

    if arr.shape[1] != 6:
        return (
            None,
            f"Expected 6 waveform channels ({', '.join(CHANNEL_NAMES)}), got shape {arr.shape}.",
        )
    if arr.shape[0] < 8:
        return (
            None,
            f"Waveform sequence has only {arr.shape[0]} time steps; at least 8 time steps are required.",
        )
    if not np.all(np.isfinite(arr)):
        return None, "Waveform contains missing (NaN) or infinite values."
    if float(np.std(arr)) == 0.0:
        return None, "Waveform signal appears completely flat (zero variation across all channels)."

    return arr, None


def _waveform_to_chart_dict(
    wf_matrix: np.ndarray,
    *,
    sampling_rate_hz: float | None = 50000.0,
) -> dict[str, Any]:
    """Convert a (T, 6) waveform matrix into chart-ready channel series."""
    ch_dict: dict[str, Any] = {
        name: wf_matrix[:, idx].tolist() for idx, name in enumerate(CHANNEL_NAMES)
    }
    if sampling_rate_hz and sampling_rate_hz > 0:
        ch_dict["time_s"] = (np.arange(wf_matrix.shape[0], dtype=np.float64) / float(sampling_rate_hz)).tolist()
    return ch_dict


def _cache_session_waveform(
    wf_dict: dict[str, Any],
    *,
    prediction_id: str | None = None,
    sample_id: str | None = None,
) -> None:
    """Keep recent waveform visualizations in active UI session memory for Reports."""
    cache = st.session_state.setdefault(_WAVEFORM_CACHE_KEY, {})
    if prediction_id:
        cache[f"pred:{prediction_id}"] = wf_dict
    if sample_id:
        cache[f"sample:{sample_id}"] = wf_dict


def _lookup_session_waveform(
    *,
    prediction_id: str | None = None,
    sample_id: str | None = None,
) -> dict[str, Any] | None:
    """Retrieve cached waveform data for an active-session report when available."""
    cache = st.session_state.get(_WAVEFORM_CACHE_KEY) or {}
    if prediction_id and f"pred:{prediction_id}" in cache:
        return cache[f"pred:{prediction_id}"]
    if sample_id and f"sample:{sample_id}" in cache:
        return cache[f"sample:{sample_id}"]
    return None


def _render_probability_chart(class_probs: dict[str, Any], *, height: int = 310) -> None:
    """Render calibrated multi-class probability distribution in canonical fault order."""
    if not class_probs:
        return
    ordered_classes = [cls for cls in FAULT_CLASS_ORDER if cls in class_probs] + [
        cls for cls in class_probs if cls not in FAULT_CLASS_ORDER
    ]
    prob_rows = [
        {"Fault Class": cls, "Probability": float(class_probs[cls])}
        for cls in ordered_classes
    ]
    fig = build_bar_chart(
        prob_rows,
        x="Fault Class",
        y="Probability",
        title="Fault Class Probability Distribution",
        height=height,
    )
    fig.update_layout(yaxis_range=[0.0, 1.0])
    st.plotly_chart(fig, use_container_width=True)


# ------------------------------------------------------------------------------
# 1. Dashboard
# ------------------------------------------------------------------------------
def render_dashboard_page(
    settings: AppSettings,
    db_summary: dict[str, Any],
    api_status: dict[str, Any],
    client: BackendApiClient,
) -> None:
    """Render concise system summary, model readiness, class distribution, and recent diagnoses."""
    render_page_header(
        "Smart Underground Cable Fault Detection",
        "AI-driven six-channel waveform fault classification, distance localization, high-resistance detection, and cable health monitoring.",
    )

    reachable = bool(api_status.get("reachable"))
    render_status_badge("ONLINE" if reachable else "OFFLINE", prefix="System Status: ")
    if not reachable:
        st.info("Live inference services are currently offline. Saved diagnosis records and system status remain visible.")

    counts = dict(db_summary.get("counts") or {})
    current_model = db_summary.get("current_model")

    offline = _load_offline_dataset_summary()
    dist_counts: dict[str, int] = dict(offline.get("class_distribution") or {})
    total_dataset_samples = int(offline.get("total_samples", 0))

    pred_hist: list[dict[str, Any]] = []
    available_models_count = int(counts.get("model_artifacts", 0))

    if reachable:
        try:
            sys_info = client.system_info()
            if isinstance(sys_info.get("database_counts"), dict):
                counts = dict(sys_info["database_counts"])
                available_models_count = int(counts.get("model_artifacts", available_models_count))
            if sys_info.get("current_model") is not None:
                current_model = sys_info["current_model"]
        except BackendApiError:
            pass

        try:
            pred_hist = client.list_prediction_history(limit=200)
        except BackendApiError:
            pred_hist = []

        try:
            ckpt_data = client.list_checkpoints()
            available_models_count = max(
                available_models_count,
                len(ckpt_data.get("pytorch_checkpoint_files", [])),
            )
        except BackendApiError:
            pass

        if not dist_counts or total_dataset_samples == 0:
            try:
                catalog = client.list_datasets()
                rel_list = catalog.get("versioned_releases", [])
                rec_list = catalog.get("sqlite_records", [])
                target_id = (
                    str(rel_list[0]["identifier"])
                    if rel_list
                    else (str(rec_list[0]["name"]) if rec_list else "")
                )
                if target_id:
                    dist_counts = _extract_class_counts(client.get_dataset_statistics(target_id))
                    total_dataset_samples = int(
                        rel_list[0].get("total_samples", sum(dist_counts.values()))
                        if rel_list
                        else rec_list[0].get("num_samples", sum(dist_counts.values()))
                    )
            except BackendApiError:
                pass

    model_ready = current_model is not None or available_models_count > 0
    model_status_text = "Ready" if model_ready else "Not Available"
    model_subtext = (
        f"{humanize_model_name(current_model.get('name'))} ({current_model.get('version')})"
        if isinstance(current_model, dict) and current_model.get("version")
        else (f"{available_models_count} model checkpoint(s)" if available_models_count else "No trained model found")
    )
    total_diagnoses = int(counts.get("fault_prediction_logs", len(pred_hist)))

    st.write("")
    render_metric_cards(
        [
            {
                "label": "System Status",
                "value": "Operational" if reachable else "Offline",
                "accent": "success" if reachable else "error",
            },
            {
                "label": "Trained Model Status",
                "value": model_status_text,
                "subtext": model_subtext,
                "accent": "teal" if model_ready else "warning",
            },
            {
                "label": "Available Dataset Samples",
                "value": f"{total_dataset_samples:,}",
                "accent": "blue",
            },
            {
                "label": "Total Diagnoses",
                "value": f"{total_diagnoses:,}",
                "accent": "cyan",
            },
        ]
    )

    # Row 1: Fault Classification Distribution + Most Recent Fault Detection Summary
    col_dist, col_latest = st.columns(2, gap="medium")
    with col_dist:
        render_section_header(
            "Fault Classification Distribution",
            "Class distribution across the six supported cable operating states.",
        )
        diag_counts: dict[str, int] = {cls: 0 for cls in FAULT_CLASS_ORDER}
        for rec in pred_hist:
            cls = str(rec.get("predicted_fault_type") or "").upper()
            if cls in diag_counts:
                diag_counts[cls] += 1

        if pred_hist:
            dist_rows = [
                {"Fault Class": cls, "Count": diag_counts[cls], "Source": "Recorded Diagnoses"}
                for cls in FAULT_CLASS_ORDER
            ]
            st.plotly_chart(
                build_bar_chart(
                    dist_rows,
                    x="Fault Class",
                    y="Count",
                    title="Diagnosis Results by Fault Class",
                    height=310,
                ),
                use_container_width=True,
            )
        elif dist_counts:
            ordered_ds_rows = [
                {"Fault Class": cls, "Samples": int(dist_counts.get(cls, 0))}
                for cls in FAULT_CLASS_ORDER
                if cls in dist_counts
            ] + [
                {"Fault Class": k, "Samples": int(v)}
                for k, v in dist_counts.items()
                if k not in FAULT_CLASS_ORDER
            ]
            st.plotly_chart(
                build_bar_chart(
                    ordered_ds_rows,
                    x="Fault Class",
                    y="Samples",
                    title="Dataset Samples by Fault Class",
                    height=310,
                ),
                use_container_width=True,
            )
        else:
            st.info("No dataset samples or diagnosis history available yet.")

    with col_latest:
        render_section_header(
            "Most Recent Fault Detection",
            "Latest recorded diagnostic result from the cable monitoring archive.",
        )
        if pred_hist:
            latest = pred_hist[0]
            fault_cls = str(latest.get("predicted_fault_type") or "UNKNOWN").upper()
            is_healthy = _normalize_is_healthy(latest)
            is_high_r = _normalize_is_high_r(latest)
            render_status_badge("HEALTHY" if is_healthy else "FAULTED", prefix="Latest Cable Health: ")
            st.write("")
            latest_rows = [
                {"Field": "Prediction ID", "Value": _format_prediction_id(latest)},
                {"Field": "Sample Reference", "Value": _extract_sample_id(latest)},
                {
                    "Field": "Predicted Fault Class",
                    "Value": f"{fault_cls} — {FAULT_CLASS_DESCRIPTIONS.get(fault_cls, humanize_fault_class(fault_cls))}",
                },
                {
                    "Field": "Estimated Fault Location",
                    "Value": _format_location_label(
                        fault_cls,
                        latest.get("predicted_distance_km"),
                        is_healthy=is_healthy,
                    ),
                },
                {"Field": "High-Resistance Detection", "Value": _format_high_r_label(is_high_r)},
                {"Field": "Cable Health", "Value": _format_cable_health_label(fault_cls, is_healthy)},
                {"Field": "Classification Confidence", "Value": f"{float(latest.get('confidence_score', 0.0)):.1%}"},
                {"Field": "Recorded At", "Value": _format_timestamp(latest.get("created_at"))},
            ]
            render_table(latest_rows, height=280)
        else:
            st.info("No fault diagnosis has been recorded yet. Run an analysis in Fault Detection & Localization.")

    # Row 2: Recent Diagnosis History
    render_section_header(
        "Recent Diagnosis History",
        "Most recent cable waveform evaluations persisted in the system database.",
    )
    render_table(
        _build_history_table_rows(pred_hist[:10]),
        height=260,
        empty_message="No diagnosis records found yet.",
    )


# ------------------------------------------------------------------------------
# 2. Fault Detection & Localization
# ------------------------------------------------------------------------------
def _render_prediction_output(pred: dict[str, Any]) -> None:
    """Render Step 4 diagnostic outputs and Step 5 saved confirmation clearly."""
    fault_cls = str(pred.get("predicted_class") or "UNKNOWN").upper()
    is_healthy = bool(pred.get("is_healthy"))
    is_high_r = bool(pred.get("is_high_r"))
    conf = float(pred.get("confidence_score", 0.0))
    location_label = _format_location_label(
        fault_cls,
        pred.get("predicted_distance_km"),
        is_healthy=is_healthy,
        precision=2,
    )
    high_r_label = _format_high_r_label(is_high_r)
    cable_health_label = _format_cable_health_label(fault_cls, is_healthy)

    st.markdown("#### Step 4: Diagnostic Results")
    render_status_badge("HEALTHY" if is_healthy else "FAULTED", prefix=f"Cable Health: {cable_health_label} — ")
    st.write("")

    render_metric_cards(
        [
            {
                "label": "Fault Classification",
                "value": fault_cls,
                "subtext": FAULT_CLASS_DESCRIPTIONS.get(fault_cls, humanize_fault_class(fault_cls)),
                "accent": "cyan",
            },
            {
                "label": "Fault Location",
                "value": location_label,
                "accent": "neutral" if is_healthy else "teal",
            },
            {
                "label": "High-Resistance Detection",
                "value": high_r_label,
                "accent": "warning" if is_high_r else "neutral",
            },
            {
                "label": "Cable Health",
                "value": cable_health_label,
                "accent": "success" if is_healthy else "error",
            },
            {
                "label": "Classification Confidence",
                "value": f"{conf:.1%}",
                "accent": "blue",
            },
        ]
    )

    _render_probability_chart(pred.get("class_probabilities") or {})

    # Step 5: Saved record confirmation
    st.markdown("#### Step 5: Saved Diagnosis Record")
    pred_id = str(pred.get("request_uuid") or "").strip()
    if not pred_id and pred.get("logged_prediction_id") is not None:
        pred_id = f"PD-{int(pred['logged_prediction_id']):04d}"
    pred_id = pred_id or "Session Only"

    saved_rows = [
        {"Field": "Prediction ID", "Recorded Value": pred_id},
        {"Field": "Sample Reference", "Recorded Value": str(pred.get("sample_id") or "Uploaded Waveform")},
        {"Field": "Predicted Fault Class", "Recorded Value": fault_cls},
        {"Field": "Estimated Fault Location", "Recorded Value": location_label},
        {"Field": "High-Resistance Detection", "Recorded Value": high_r_label},
        {"Field": "Cable Health", "Recorded Value": cable_health_label},
        {"Field": "Prediction Timestamp", "Recorded Value": _format_timestamp(pred.get("predicted_at_utc"))},
    ]
    render_table(saved_rows, height=265)


def render_fault_detection_page(client: BackendApiClient) -> None:
    """Render 5-step waveform input, 6-channel visualization, prediction, and saving workflow."""
    render_page_header(
        "Fault Detection & Localization",
        "Inspect six-channel cable waveforms and diagnose fault type, distance in km, high-resistance condition, and cable health.",
    )

    try:
        ckpt_data = client.list_checkpoints()
    except BackendApiError as exc:
        st.warning(exc.user_message)
        return

    pt_files, prod_flags = _order_checkpoints_production_first(ckpt_data)
    if not pt_files:
        st.info("No trained diagnosis model is currently available.")
        return

    ckpt_labels = {
        str(item["checkpoint_path"]): _derive_checkpoint_label(
            item,
            idx,
            is_production=prod_flags.get(str(item["checkpoint_path"]), False),
        )
        for idx, item in enumerate(pt_files, start=1)
    }

    st.markdown("#### Step 1: Input Waveform")
    sel_ckpt = select_mapped_option("Diagnosis Model", ckpt_labels)

    source_mode = st.radio(
        "Waveform Input Source",
        options=["Select Stored Dataset Sample", "Upload Waveform File (.npy or .csv)"],
        horizontal=True,
    )

    wf_matrix: np.ndarray | None = None
    sample_label = "Uploaded Waveform"
    sampling_rate_hz = 50000.0

    if source_mode == "Select Stored Dataset Sample":
        df_test, tensor_test, loaded_fs = _load_test_sample_catalog(client)
        if df_test is not None and tensor_test is not None and len(df_test) > 0:
            sampling_rate_hz = loaded_fs
            class_filter = st.selectbox(
                "Filter Stored Samples by Class",
                options=["All", *FAULT_CLASS_ORDER],
            )
            indices = list(range(len(df_test)))
            if class_filter != "All" and "operating_class" in df_test.columns:
                indices = [
                    i
                    for i in indices
                    if str(df_test.iloc[i].get("operating_class", "")).upper() == class_filter
                ]

            if indices:
                opt_map = {}
                for display_pos, i in enumerate(indices, start=1):
                    row_meta = df_test.iloc[i]
                    cls_name = str(row_meta.get("operating_class") or "Sample").upper()
                    raw_loc = row_meta.get("fault_location_km")
                    loc_txt = _format_location_label(cls_name, None if pd.isna(raw_loc) else raw_loc)
                    opt_map[i] = f"Sample #{display_pos} — {cls_name} ({loc_txt})"
                picked = select_mapped_option("Select Stored Cable Waveform", opt_map)
                wf_matrix = np.asarray(tensor_test[picked], dtype=np.float32)
                sample_label = opt_map[picked]
            else:
                st.info(f"No stored test samples available for class {class_filter}.")
        else:
            st.info("No stored test dataset samples found. Switch to Upload Waveform File (.npy or .csv).")
    else:
        st.caption(
            "Required format: 6 channels in exact order (Va, Vb, Vc, Ia, Ib, Ic), "
            "minimum 8 time steps, finite numeric values."
        )
        uploaded = st.file_uploader(
            "Upload 6-channel waveform (.npy or .csv)",
            type=["npy", "csv"],
        )
        if uploaded is not None:
            parsed, err_msg = _parse_and_validate_uploaded_waveform(uploaded.read(), uploaded.name)
            if err_msg:
                st.error(f"Input validation failed: {err_msg}")
            elif parsed is not None:
                wf_matrix = parsed
                sample_label = uploaded.name

    if wf_matrix is not None:
        render_metric_cards(
            [
                {"label": "Selected Input", "value": sample_label, "accent": "cyan"},
                {"label": "Channels", "value": "6 (Va, Vb, Vc, Ia, Ib, Ic)", "accent": "teal"},
                {"label": "Time Steps", "value": f"{wf_matrix.shape[0]:,}", "accent": "blue"},
                {"label": "Input Validation", "value": "Valid", "accent": "success"},
            ]
        )

        # Step 2: Synchronized 6-Channel Waveform Visualization
        st.markdown("#### Step 2: Synchronized Six-Channel Waveform Visualization")
        ch_preview = _waveform_to_chart_dict(wf_matrix, sampling_rate_hz=sampling_rate_hz)
        st.plotly_chart(
            build_waveform_figure(ch_preview, f"Six-Channel Waveform — {sample_label}"),
            use_container_width=True,
        )

        # Step 3: Run Fault Prediction
        st.markdown("#### Step 3: Run Fault Prediction")
        if st.button("Run Fault Prediction", type="primary"):
            try:
                with st.spinner("Running CNN–BiLSTM–SE fault detection and localization..."):
                    pred = client.predict_fault(
                        {
                            "checkpoint_path": sel_ckpt,
                            "waveforms": wf_matrix.tolist(),
                            "sample_id": sample_label,
                            "input_layout": "btc",
                            "persist_to_db": True,
                        }
                    )
                pred["sample_id"] = pred.get("sample_id") or sample_label
                saved_id = str(pred.get("request_uuid") or "").strip()
                if not saved_id and pred.get("logged_prediction_id") is not None:
                    saved_id = f"PD-{int(pred['logged_prediction_id']):04d}"
                _cache_session_waveform(
                    ch_preview,
                    prediction_id=saved_id or None,
                    sample_id=str(pred["sample_id"]),
                )
                st.session_state[_LAST_PRED_KEY] = pred
                if pred.get("logged_prediction_id") is not None:
                    st.success("Diagnosis completed and saved to Diagnosis History.")
            except BackendApiError as exc:
                st.error(f"Fault prediction failed: {exc.user_message}")

        active_pred = st.session_state.get(_LAST_PRED_KEY)
        if isinstance(active_pred, dict) and active_pred.get("sample_id") == sample_label:
            _render_prediction_output(active_pred)


# ------------------------------------------------------------------------------
# 3. Diagnosis History
# ------------------------------------------------------------------------------
def render_diagnosis_history_page(client: BackendApiClient) -> None:
    """Render searchable, filterable history of saved fault diagnosis records."""
    render_page_header(
        "Diagnosis History",
        "Search, filter, and inspect saved underground cable fault predictions and localization records.",
    )

    try:
        records = client.list_prediction_history(limit=200)
    except BackendApiError as exc:
        st.warning(exc.user_message)
        return

    artifacts: list[dict[str, Any]] = []
    try:
        artifacts = list(client.list_checkpoints().get("sqlite_model_artifacts", []))
    except BackendApiError:
        pass

    if not records:
        st.info("No diagnosis history records found yet. Run a prediction in Fault Detection & Localization first.")
        return

    fc1, fc2 = st.columns([2, 1], gap="medium")
    search_query = fc1.text_input(
        "Search by Prediction ID or Sample ID",
        placeholder="Enter Prediction ID or Sample ID...",
    ).strip().lower()
    class_filter = fc2.selectbox(
        "Filter by Fault Class",
        options=["All", *FAULT_CLASS_ORDER],
    )

    filtered: list[dict[str, Any]] = []
    for rec in records:
        fault_cls = str(rec.get("predicted_fault_type") or "").upper()
        if class_filter != "All" and fault_cls != class_filter:
            continue
        pred_id = _format_prediction_id(rec).lower()
        samp_id = _extract_sample_id(rec).lower()
        if search_query and search_query not in pred_id and search_query not in samp_id:
            continue
        filtered.append(rec)

    faulted_cnt = sum(1 for r in filtered if not _normalize_is_healthy(r))
    high_r_cnt = sum(1 for r in filtered if _normalize_is_high_r(r))
    render_metric_cards(
        [
            {"label": "Matching Records", "value": len(filtered), "accent": "cyan"},
            {"label": "Faulted Cases", "value": faulted_cnt, "accent": "error" if faulted_cnt else "neutral"},
            {"label": "High-R Cases", "value": high_r_cnt, "accent": "warning" if high_r_cnt else "neutral"},
            {"label": "Healthy Cases", "value": len(filtered) - faulted_cnt, "accent": "success"},
        ]
    )

    render_section_header("Saved Diagnosis Records")
    render_table(
        _build_history_table_rows(filtered),
        height=300,
        empty_message="No diagnosis records match your current search or fault class filter.",
    )

    if not filtered:
        return

    render_section_header("Inspect Diagnosis Details", "Select a record above to review full diagnostic outputs.")
    opt_map = {
        idx: f"{_format_prediction_id(rec)} — {str(rec.get('predicted_fault_type') or '').upper()} — {_format_timestamp(rec.get('created_at'))}"
        for idx, rec in enumerate(filtered)
    }
    sel_idx = select_mapped_option("Select Diagnosis Record", opt_map)
    selected = filtered[sel_idx]

    diag = _extract_diag(selected)
    fault_cls = str(selected.get("predicted_fault_type") or "UNKNOWN").upper()
    is_healthy = _normalize_is_healthy(selected)
    is_high_r = _normalize_is_high_r(selected)
    pred_id = _format_prediction_id(selected)
    sample_id = _extract_sample_id(selected)

    detail_rows = [
        {"Field": "Prediction ID", "Value": pred_id},
        {"Field": "Sample ID", "Value": sample_id},
        {
            "Field": "Predicted Fault Class",
            "Value": f"{fault_cls} — {FAULT_CLASS_DESCRIPTIONS.get(fault_cls, humanize_fault_class(fault_cls))}",
        },
        {
            "Field": "Estimated Fault Location",
            "Value": _format_location_label(
                fault_cls,
                selected.get("predicted_distance_km"),
                is_healthy=is_healthy,
            ),
        },
        {"Field": "High-Resistance Detection", "Value": _format_high_r_label(is_high_r)},
        {"Field": "Cable Health", "Value": _format_cable_health_label(fault_cls, is_healthy)},
        {"Field": "Classification Confidence", "Value": f"{float(selected.get('confidence_score', 0.0)):.1%}"},
        {"Field": "Diagnosis Model", "Value": _resolve_model_display(selected, artifacts=artifacts)},
        {"Field": "Prediction Date & Time", "Value": _format_timestamp(selected.get("created_at"))},
    ]
    d_col1, d_col2 = st.columns([1.05, 1.0], gap="medium")
    with d_col1:
        render_table(detail_rows, height=330)
    with d_col2:
        if isinstance(diag.get("class_probabilities"), dict) and diag["class_probabilities"]:
            _render_probability_chart(diag["class_probabilities"], height=330)
        else:
            st.info("Per-class probability breakdown was not recorded for this entry.")


# ------------------------------------------------------------------------------
# 4. Reports
# ------------------------------------------------------------------------------
def _build_markdown_diagnostic_report(report_fields: dict[str, str]) -> str:
    """Build a clean, exportable Markdown diagnostic report from real record fields."""
    lines = [
        f"# {_PROJECT_TITLE} — Diagnostic Report",
        "",
        "| Field | Value |",
        "|---|---|",
    ]
    for k, v in report_fields.items():
        lines.append(f"| {k} | {v} |")
    lines.append("")
    return "\n".join(lines)


def render_reports_page(
    client: BackendApiClient,
    db_summary: dict[str, Any] | None = None,
) -> None:
    """Render real-data fault diagnosis reports and CSV/Markdown export controls."""
    render_page_header(
        "Reports",
        "Generate and export structured diagnostic reports directly from saved cable fault evaluations.",
    )

    try:
        records = client.list_prediction_history(limit=200)
    except BackendApiError as exc:
        st.warning(exc.user_message)
        return

    if not records:
        st.info("No fault diagnosis records are available yet. Run a prediction first to generate a diagnostic report.")
        return

    artifacts: list[dict[str, Any]] = []
    try:
        artifacts = list(client.list_checkpoints().get("sqlite_model_artifacts", []))
    except BackendApiError:
        pass

    opt_map = {
        idx: f"{_format_prediction_id(rec)} — {str(rec.get('predicted_fault_type') or '').upper()} — {_extract_sample_id(rec)} ({_format_timestamp(rec.get('created_at'))})"
        for idx, rec in enumerate(records)
    }
    sel_idx = select_mapped_option("Select Diagnosis Record for Report", opt_map)
    record = records[sel_idx]

    fault_cls = str(record.get("predicted_fault_type") or "UNKNOWN").upper()
    is_healthy = _normalize_is_healthy(record)
    is_high_r = _normalize_is_high_r(record)
    pred_id = _format_prediction_id(record)
    sample_id = _extract_sample_id(record)
    pred_date = _format_timestamp(record.get("created_at"))
    loc_label = _format_location_label(
        fault_cls,
        record.get("predicted_distance_km"),
        is_healthy=is_healthy,
    )
    high_r_label = _format_high_r_label(is_high_r)
    health_label = _format_cable_health_label(fault_cls, is_healthy)
    conf_label = f"{float(record.get('confidence_score', 0.0)):.1%}"
    model_info = _resolve_model_display(record, db_summary=db_summary, artifacts=artifacts)

    report_fields: dict[str, str] = {
        "Project Title": _PROJECT_TITLE,
        "Prediction ID": pred_id,
        "Prediction Date": pred_date,
        "Input Sample Information": sample_id,
        "Predicted Fault Class": f"{fault_cls} ({FAULT_CLASS_DESCRIPTIONS.get(fault_cls, humanize_fault_class(fault_cls))})",
        "Estimated Fault Location": loc_label,
        "High-Resistance Detection": high_r_label,
        "Cable Health": health_label,
        "Classification Confidence": conf_label,
        "Model Information": model_info,
    }

    render_section_header("Diagnostic Report Summary", f"Official evaluation summary for {pred_id}.")
    render_status_badge("HEALTHY" if is_healthy else "FAULTED", prefix=f"Cable Health: {health_label} — ")
    st.write("")

    report_rows = [{"Report Field": k, "Recorded Value": v} for k, v in report_fields.items()]
    render_table(report_rows, height=380)

    cached_wf = _lookup_session_waveform(prediction_id=pred_id, sample_id=sample_id)
    render_section_header("Six-Channel Waveform Visualization")
    if cached_wf is not None:
        st.plotly_chart(
            build_waveform_figure(cached_wf, f"Six-Channel Waveform — {sample_id}"),
            use_container_width=True,
        )
    else:
        st.info(
            "Waveform trace preview is available for predictions run during the active session "
            "(raw waveform arrays are not stored in the archive database)."
        )

    diag = _extract_diag(record)
    if isinstance(diag.get("class_probabilities"), dict) and diag["class_probabilities"]:
        _render_probability_chart(diag["class_probabilities"], height=290)

    render_section_header("Export Report")
    safe_slug = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in pred_id)
    single_csv_df = pd.DataFrame([report_fields])
    history_csv_df = pd.DataFrame(_build_history_table_rows(records))
    md_report = _build_markdown_diagnostic_report(report_fields)

    ex1, ex2, ex3 = st.columns(3, gap="medium")
    ex1.download_button(
        "Download Selected Report (CSV)",
        data=single_csv_df.to_csv(index=False),
        file_name=f"diagnostic_report_{safe_slug}.csv",
        mime="text/csv",
    )
    ex2.download_button(
        "Download Selected Report (Markdown)",
        data=md_report,
        file_name=f"diagnostic_report_{safe_slug}.md",
        mime="text/markdown",
    )
    ex3.download_button(
        "Export All Diagnosis History (CSV)",
        data=history_csv_df.to_csv(index=False),
        file_name="diagnosis_history_report.csv",
        mime="text/csv",
    )
