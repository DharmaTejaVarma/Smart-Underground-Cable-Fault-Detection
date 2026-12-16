"""Phase 10 scientific comparison benchmark, ablation runner, and multi-format report generator."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.core.config import AppSettings, get_settings
from src.core.exceptions import DomainValidationError
from src.core.logging import get_logger
from src.dataset.labeling import INDEX_TO_CLASS, OPERATING_CLASS_ORDER
from src.dataset.loader import ManagedDatasetBundle
from src.evaluation.ablation import (
    AblationEffectRecord,
    ModelEfficiencyRecord,
    benchmark_ml_baseline,
    benchmark_pytorch_model,
    compute_ablation_effects,
)
from src.evaluation.distance_analysis import (
    DistanceRangeConfig,
    DistanceRangeErrorRow,
    evaluate_errors_by_distance_range,
)
from src.evaluation.paper_comparison import (
    PaperComparisonReport,
    build_paper_comparison_report,
)
from src.evaluation.visualization import (
    plot_ablation_contributions,
    plot_confusion_matrices_grid,
    plot_distance_range_errors,
    plot_model_comparison_overview,
    plot_prediction_vs_actual_distance,
)
from src.models.baseline.evaluation import (
    ClassificationMetricsReport,
    RegressionMetricsReport,
    compute_classification_metrics,
    compute_regression_metrics,
)
from src.models.baseline.features import FeatureExtractionConfig, WaveformFeatureExtractor
from src.models.baseline.pipeline import BASE_PAPER_DISCLAIMER
from src.models.baseline.random_forest import (
    RandomForestClassifierConfig,
    RandomForestFaultClassifier,
)
from src.models.baseline.rf_regressor import (
    RandomForestDistanceRegressor,
    RandomForestRegressorConfig,
)
from src.models.baseline.svm import SVMFaultClassifier, SVMFaultClassifierConfig
from src.models.deep_learning.evaluate import (
    BinaryHeadMetricsReport,
    compute_binary_head_metrics,
)
from src.models.deep_learning.losses import (
    HEALTHY_CLASS_INDEX,
    HIGH_R_CLASS_INDEX,
    MultiTaskLossConfig,
)
from src.models.deep_learning.multi_task_model import MultiTaskModelConfig
from src.models.deep_learning.predict import (
    WaveformSource,
    load_model_checkpoint,
    select_bundle_waveforms,
)
from src.models.deep_learning.train import (
    MultiTaskTrainer,
    MultiTaskTrainingConfig,
    _compute_split_signature,
    _validate_disjoint_splits,
)

logger = get_logger("evaluation.comparison")


class ComparisonExperimentConfig(BaseModel):
    """Unified configuration guaranteeing identical splits & preprocessing across all models."""

    comparison_name: str = Field(default="scientific_comparison", min_length=1, max_length=120)
    dataset_name: str = "cable_fault_dataset"
    dataset_version: str = "v1.0.0"
    waveform_source: WaveformSource = "auto_processed_first"
    random_seed: int = Field(default=42, ge=0)
    include_bilstm_only_ablation: bool = True

    # Shared deep learning hyperparameters applied uniformly to every neural variant
    dl_epochs: int = Field(default=20, ge=1)
    dl_batch_size: int = Field(default=16, ge=1)
    dl_learning_rate: float = Field(default=1e-3, gt=0.0)
    dl_weight_decay: float = Field(default=1e-4, ge=0.0)
    dl_early_stopping_patience: int = Field(default=6, ge=1)
    dl_enable_tensorboard: bool = False
    dl_base_model_config: MultiTaskModelConfig | None = None
    dl_loss_config: MultiTaskLossConfig = Field(default_factory=MultiTaskLossConfig)

    # Traditional ML hyperparameters
    rf_n_estimators: int = Field(default=100, ge=10, le=1000)
    svm_c: float = Field(default=10.0, gt=0.0)

    # Distance-range analysis
    distance_range_bins: int = Field(default=5, ge=2, le=20)
    is_identical_to_paper_dataset: bool = False


class ModelComparisonSummary(BaseModel):
    """Unified per-model test evaluation & efficiency summary row."""

    model_name: str
    model_family: str
    description: str
    high_r_eval_source: str
    health_eval_source: str
    accuracy: float
    balanced_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    mae_km: float | None = None
    rmse_km: float | None = None
    r2_score: float | None = None
    max_error_km: float | None = None
    median_abs_error_km: float | None = None
    e2e_mae_km: float | None = None
    high_r_precision: float
    high_r_recall: float
    high_r_f1: float
    cable_health_precision: float
    cable_health_recall: float
    cable_health_f1: float
    fault_detection_precision: float
    fault_detection_recall: float
    fault_detection_f1: float
    total_parameters: int | None = None
    artifact_size_mb: float
    single_sample_latency_ms: float
    batch_inference_ms: float


class ScientificComparisonReport(BaseModel):
    """Comprehensive Phase 10 comparison, ablation, base-paper audit, and file artifacts."""

    comparison_name: str
    dataset_name: str
    dataset_version: str
    waveform_source_used: str
    split_sizes: dict[str, int]
    split_signature_sha256: str
    test_sample_ids: list[str]
    model_summaries: list[ModelComparisonSummary]
    confusion_matrices: dict[str, list[list[int]]]
    high_r_reports: dict[str, BinaryHeadMetricsReport]
    cable_health_reports: dict[str, BinaryHeadMetricsReport]
    fault_detection_reports: dict[str, BinaryHeadMetricsReport]
    distance_range_errors: list[DistanceRangeErrorRow]
    efficiency_benchmarks: list[ModelEfficiencyRecord]
    ablation_effects: list[AblationEffectRecord]
    paper_comparison: PaperComparisonReport
    empirical_findings: list[str]
    saved_paths: dict[str, Any]
    disclaimer: str = BASE_PAPER_DISCLAIMER
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


def _deep_learning_variant_specs(include_bilstm_only: bool) -> list[dict[str, Any]]:
    """Define ordered neural architecture variants covering prompt models + CNN ablation."""
    specs = [
        {
            "name": "1d_cnn",
            "description": "Branch A (1D-CNN only), 2 core heads (6-class + masked distance)",
            "use_cnn": True,
            "use_bilstm": False,
            "use_se_attention": False,
            "use_auxiliary_heads": False,
        },
    ]
    if include_bilstm_only:
        specs.append(
            {
                "name": "bilstm_only",
                "description": "Branch B (Bi-LSTM only, for CNN ablation), 2 core heads",
                "use_cnn": False,
                "use_bilstm": True,
                "use_se_attention": False,
                "use_auxiliary_heads": False,
            }
        )
    specs.extend(
        [
            {
                "name": "cnn_bilstm",
                "description": "CNN + Bi-LSTM fused without SE attention, 2 core heads",
                "use_cnn": True,
                "use_bilstm": True,
                "use_se_attention": False,
                "use_auxiliary_heads": False,
            },
            {
                "name": "cnn_bilstm_se",
                "description": "CNN + Bi-LSTM + SE Attention fusion, 2 core heads",
                "use_cnn": True,
                "use_bilstm": True,
                "use_se_attention": True,
                "use_auxiliary_heads": False,
            },
            {
                "name": "full_cnn_bilstm_se_multitask",
                "description": "Full CNN + Bi-LSTM + SE Multi-Task (6-class + distance + High-R + health)",
                "use_cnn": True,
                "use_bilstm": True,
                "use_se_attention": True,
                "use_auxiliary_heads": True,
            },
        ]
    )
    return specs


def _evaluate_binary_slice(
    *,
    model_name: str,
    y_cls_true: np.ndarray,
    y_cls_pred: np.ndarray,
    cls_probs: np.ndarray,
    high_r_pred_override: np.ndarray | None = None,
    high_r_prob_override: np.ndarray | None = None,
    health_pred_override: np.ndarray | None = None,
    health_prob_override: np.ndarray | None = None,
) -> tuple[BinaryHeadMetricsReport, BinaryHeadMetricsReport, BinaryHeadMetricsReport]:
    """Compute High-R, Cable Health (Healthy=1), and Fault Detection (Faulted=1) binary reports."""
    y_hr_true = (y_cls_true == HIGH_R_CLASS_INDEX).astype(np.int64)
    y_hr_pred = (
        high_r_pred_override
        if high_r_pred_override is not None
        else (y_cls_pred == HIGH_R_CLASS_INDEX).astype(np.int64)
    )
    y_hr_prob = (
        high_r_prob_override
        if high_r_prob_override is not None
        else cls_probs[:, HIGH_R_CLASS_INDEX]
    )

    y_healthy_true = (y_cls_true == HEALTHY_CLASS_INDEX).astype(np.int64)
    y_healthy_pred = (
        health_pred_override
        if health_pred_override is not None
        else (y_cls_pred == HEALTHY_CLASS_INDEX).astype(np.int64)
    )
    y_healthy_prob = (
        health_prob_override
        if health_prob_override is not None
        else cls_probs[:, HEALTHY_CLASS_INDEX]
    )

    hr_rep = compute_binary_head_metrics(
        head_name="high_r_detection",
        split_name="test",
        positive_label="HIGH_R",
        y_true=y_hr_true,
        y_pred=y_hr_pred,
        y_prob=y_hr_prob,
    )
    hl_rep = compute_binary_head_metrics(
        head_name="cable_health_classification",
        split_name="test",
        positive_label="HEALTHY",
        y_true=y_healthy_true,
        y_pred=y_healthy_pred,
        y_prob=y_healthy_prob,
    )
    fd_rep = compute_binary_head_metrics(
        head_name="cable_fault_detection",
        split_name="test",
        positive_label="FAULTED",
        y_true=(1 - y_healthy_true),
        y_pred=(1 - y_healthy_pred),
        y_prob=(1.0 - y_healthy_prob),
    )
    return hr_rep, hl_rep, fd_rep


def _build_scientific_findings(
    summaries: list[ModelComparisonSummary],
    ablation_effects: list[AblationEffectRecord],
    paper_report: PaperComparisonReport,
) -> list[str]:
    """Synthesize strictly factual, non-fabricated conclusions directly from observed metrics."""
    findings: list[str] = []
    if summaries:
        best_cls = max(summaries, key=lambda r: (r.macro_f1, r.accuracy))
        findings.append(
            f"Best 6-class test classification Macro-F1 observed: '{best_cls.model_name}' "
            f"(Macro-F1={best_cls.macro_f1:.4f}, Accuracy={best_cls.accuracy:.4f})."
        )
        loc_candidates = [r for r in summaries if r.mae_km is not None]
        if loc_candidates:
            best_loc = min(loc_candidates, key=lambda r: float(r.mae_km or 999.0))
            findings.append(
                f"Lowest fault localization test MAE observed: '{best_loc.model_name}' "
                f"(MAE={best_loc.mae_km:.4f} km, RMSE={best_loc.rmse_km:.4f} km)."
            )
        best_hr = max(summaries, key=lambda r: r.high_r_f1)
        findings.append(
            f"Highest High-R detection test F1 observed: '{best_hr.model_name}' "
            f"(F1={best_hr.high_r_f1:.4f}, Precision={best_hr.high_r_precision:.4f}, "
            f"Recall={best_hr.high_r_recall:.4f})."
        )
        fastest = min(summaries, key=lambda r: r.single_sample_latency_ms)
        findings.append(
            f"Fastest single-sample inference latency: '{fastest.model_name}' "
            f"({fastest.single_sample_latency_ms:.3f} ms/sample)."
        )

    for ab in ablation_effects:
        findings.append(ab.observed_interpretation)

    findings.append(paper_report.audit.scientific_caveat)
    return findings


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-Flavored Markdown table without external dependencies."""
    if df.empty:
        return "_No data available._"
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    separator = "| " + " | ".join("---" for _ in cols) + " |"
    body: list[str] = []
    for row in df.itertuples(index=False, name=None):
        formatted = []
        for val in row:
            if val is None or (isinstance(val, float) and np.isnan(val)):
                formatted.append("N/A")
            elif isinstance(val, float):
                formatted.append(f"{val:.4f}")
            else:
                formatted.append(str(val).replace("|", "\\|"))
        body.append("| " + " | ".join(formatted) + " |")
    return "\n".join([header, separator, *body])


def _render_markdown_and_html_report(
    report: ScientificComparisonReport,
    *,
    md_path: Path,
    html_path: Path,
) -> None:
    """Write human-readable scientific Markdown and visual HTML reports from observed data."""
    summary_df = pd.DataFrame([s.model_dump(mode="json") for s in report.model_summaries])
    ablation_df = pd.DataFrame([a.model_dump(mode="json") for a in report.ablation_effects])
    paper_df = pd.DataFrame([p.model_dump(mode="json") for p in report.paper_comparison.comparisons])
    dist_df = pd.DataFrame([d.model_dump(mode="json") for d in report.distance_range_errors])

    lines: list[str] = [
        f"# Scientific Model Comparison & Evaluation Report: `{report.comparison_name}`",
        "",
        f"- **Dataset / Version:** `{report.dataset_name}` (`{report.dataset_version}`)",
        f"- **Waveform Preprocessing Source:** `{report.waveform_source_used}`",
        f"- **Shared Split Sizes:** train={report.split_sizes.get('train', 0)}, val={report.split_sizes.get('val', 0)}, test={report.split_sizes.get('test', 0)}",
        f"- **Split Signature (SHA-256):** `{report.split_signature_sha256}`",
        "",
        "> **Methodological Integrity Disclaimer:** " + report.disclaimer,
        "",
        "## 1. Overall Model Comparison (Identical Test Split)",
        "",
        _df_to_markdown(
            summary_df[
                [
                    "model_name",
                    "model_family",
                    "accuracy",
                    "macro_precision",
                    "macro_recall",
                    "macro_f1",
                    "mae_km",
                    "rmse_km",
                    "r2_score",
                    "max_error_km",
                    "high_r_f1",
                    "cable_health_f1",
                    "total_parameters",
                    "artifact_size_mb",
                    "single_sample_latency_ms",
                ]
            ]
        )
        if not summary_df.empty
        else "_No summary data._",
        "",
        "![Overview Chart](../figures/model_comparison_overview.png)",
        "",
        "## 2. Six-Class Confusion Matrices & Predicted vs. Actual Distance",
        "",
        "![Confusion Matrices Grid](../figures/confusion_matrices_grid.png)",
        "",
        "![Prediction vs Actual Distance](../figures/prediction_vs_actual_distance.png)",
        "",
        "## 3. Fault Localization Error by Distance Range",
        "",
        _df_to_markdown(dist_df) if not dist_df.empty else "_No distance bins._",
        "",
        "![Distance Range Errors](../figures/distance_range_errors.png)",
        "",
        "## 4. Ablation Experiments (CNN, Bi-LSTM, SE Attention, Auxiliary Heads)",
        "",
        _df_to_markdown(ablation_df) if not ablation_df.empty else "_No ablation pairs._",
        "",
        "![Ablation Contributions](../figures/ablation_contributions.png)",
        "",
        "## 5. Base Paper Comparison (~1.6 km Reference) & Definition Audit",
        "",
        f"- **Error Definition Mathematically Equivalent:** `{report.paper_comparison.audit.error_definition_mathematically_equivalent}`",
        f"- **Dataset Identical to Base Paper:** `{report.paper_comparison.audit.is_dataset_identical}`",
        f"- **Audit Note:** {report.paper_comparison.audit.scientific_caveat}",
        "",
        _df_to_markdown(paper_df) if not paper_df.empty else "_No comparison rows._",
        "",
        "## 6. Factual Empirical Observations",
        "",
    ]
    for finding in report.empirical_findings:
        lines.append(f"- {finding}")

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")

    # Visual standalone HTML report referencing relative figure PNGs cleanly.
    table_cls = summary_df.to_html(index=False, classes="data-table", border=0)
    table_abl = ablation_df.to_html(index=False, classes="data-table", border=0)
    table_pap = paper_df.to_html(index=False, classes="data-table", border=0)
    findings_html = "".join(f"<li>{f}</li>" for f in report.empirical_findings)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Scientific Comparison Report - {report.comparison_name}</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 28px auto; max-width: 1200px; color: #1e293b; line-height: 1.5; }}
  h1, h2 {{ color: #0f172a; border-bottom: 1px solid #cbd5e1; padding-bottom: 6px; }}
  .callout {{ background: #fef3c7; border-left: 4px solid #d97706; padding: 12px 16px; margin: 16px 0; }}
  .data-table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin: 14px 0; }}
  .data-table th, .data-table td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; }}
  .data-table th {{ background: #f1f5f9; }}
  img {{ max-width: 100%; border: 1px solid #e2e8f0; margin: 12px 0; }}
</style>
</head>
<body>
<h1>Phase 10 Scientific Model Comparison Report: {report.comparison_name}</h1>
<p><strong>Dataset:</strong> {report.dataset_name} ({report.dataset_version}) &bull;
<strong>Waveform Source:</strong> {report.waveform_source_used} &bull;
<strong>Splits:</strong> train={report.split_sizes.get('train', 0)}, val={report.split_sizes.get('val', 0)}, test={report.split_sizes.get('test', 0)}</p>
<p><strong>Split Signature (SHA-256):</strong> <code>{report.split_signature_sha256}</code></p>
<div class="callout"><strong>Scientific Integrity Notice:</strong> {report.disclaimer}</div>
<h2>1. Unified Test Comparison Table</h2>
{table_cls}
<img src="../figures/model_comparison_overview.png" alt="Model Comparison Overview">
<h2>2. Confusion Matrices & Predicted vs Actual Distance</h2>
<img src="../figures/confusion_matrices_grid.png" alt="Confusion Matrices">
<img src="../figures/prediction_vs_actual_distance.png" alt="Predicted vs Actual Distance">
<h2>3. Error Analysis Across Fault Distance Ranges</h2>
<img src="../figures/distance_range_errors.png" alt="Distance Range Errors">
<h2>4. Ablation Study Contributions</h2>
{table_abl}
<img src="../figures/ablation_contributions.png" alt="Ablation Contributions">
<h2>5. Base Paper Comparison (~1.6 km Average Location Error Audit)</h2>
<p>{report.paper_comparison.audit.scientific_caveat}</p>
{table_pap}
<h2>6. Key Observed Findings</h2>
<ul>{findings_html}</ul>
</body>
</html>"""
    html_path.write_text(html_content, encoding="utf-8")


class ModelComparisonRunner:
    """Runs ML baselines and neural ablation/full variants on identical splits and writes all reports."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()

    def run(
        self,
        splits: dict[str, ManagedDatasetBundle],
        *,
        config: ComparisonExperimentConfig | None = None,
        output_root: Path | None = None,
    ) -> ScientificComparisonReport:
        """Execute full comparison suite across ML baselines and deep learning architectures."""
        _validate_disjoint_splits(splits, require_test=True)
        cfg = config or ComparisonExperimentConfig(
            dataset_name=splits["train"].dataset_name,
            dataset_version=splits["train"].dataset_version,
            random_seed=self.settings.simulation.random_seed,
        )

        # Resolve waveforms with identical preprocessing selection across ALL models.
        x_train, resolved_wf_source = select_bundle_waveforms(
            splits["train"], waveform_source=cfg.waveform_source
        )
        x_test, _ = select_bundle_waveforms(splits["test"], waveform_source=cfg.waveform_source)

        y_cls_train = splits["train"].y_class.astype(np.int64)
        y_dist_train = splits["train"].y_distance_km.astype(np.float64)
        y_cls_test = splits["test"].y_class.astype(np.int64)
        y_dist_test = splits["test"].y_distance_km.astype(np.float64)

        split_sig = _compute_split_signature(splits)
        base_out = output_root or self.settings.resolve_path(self.settings.model.experiments_dir)
        exp_dir = base_out / cfg.comparison_name
        ml_dir = exp_dir / "models" / "baselines"
        dl_dir = exp_dir / "models" / "deep_learning"
        csv_dir = exp_dir / "csv"
        json_dir = exp_dir / "json"
        fig_dir = exp_dir / "figures"
        rep_dir = exp_dir / "report"
        for d in (ml_dir, dl_dir, csv_dir, json_dir, fig_dir, rep_dir):
            d.mkdir(parents=True, exist_ok=True)

        # ------------------------------------------------------------------
        # Part A: Traditional ML Baselines (Random Forest + SVM + Ensemble)
        # ------------------------------------------------------------------
        feat_cfg = FeatureExtractionConfig(
            sampling_rate_hz=splits["train"].sampling_rate_hz,
            nominal_frequency_hz=self.settings.cable.nominal_frequency_hz,
        )
        extractor = WaveformFeatureExtractor(feat_cfg)
        train_feats = extractor.extract_batch(x_train)
        test_feats = extractor.extract_batch(x_test)

        rf_clf = RandomForestFaultClassifier(
            RandomForestClassifierConfig(
                n_estimators=cfg.rf_n_estimators,
                random_state=cfg.random_seed,
                feature_config=feat_cfg,
            )
        ).fit_from_features(train_feats, y_cls_train)

        svm_clf = SVMFaultClassifier(
            SVMFaultClassifierConfig(
                c=cfg.svm_c,
                probability=True,
                random_state=cfg.random_seed,
                feature_config=feat_cfg,
            )
        ).fit_from_features(train_feats, y_cls_train)

        rf_reg = RandomForestDistanceRegressor(
            RandomForestRegressorConfig(
                n_estimators=cfg.rf_n_estimators,
                random_state=cfg.random_seed,
                cable_length_km=splits["train"].cable_length_km,
                feature_config=feat_cfg,
            )
        ).fit_from_features(train_feats, y_dist_train, y_class=y_cls_train)

        rf_path = rf_clf.save(ml_dir / "rf_classifier")
        svm_path = svm_clf.save(ml_dir / "svm_classifier")
        reg_path = rf_reg.save(ml_dir / "rf_regressor")

        rf_probs = np.asarray(rf_clf.estimator.predict_proba(test_feats), dtype=np.float64)
        svm_probs = np.asarray(svm_clf.pipeline.predict_proba(test_feats), dtype=np.float64)
        ens_probs = 0.5 * rf_probs + 0.5 * svm_probs

        reg_pred_raw = np.clip(
            np.asarray(rf_reg.estimator.predict(test_feats), dtype=np.float64),
            0.0,
            splits["test"].cable_length_km,
        )

        summaries: list[ModelComparisonSummary] = []
        confusion_matrices: dict[str, list[list[int]]] = {}
        high_r_reports: dict[str, BinaryHeadMetricsReport] = {}
        health_reports: dict[str, BinaryHeadMetricsReport] = {}
        fault_det_reports: dict[str, BinaryHeadMetricsReport] = {}
        distance_preds_for_plot: dict[str, np.ndarray] = {}
        efficiency_records: list[ModelEfficiencyRecord] = []
        all_range_rows: list[DistanceRangeErrorRow] = []
        metrics_lookup: dict[str, dict[str, Any]] = {}

        pred_table = pd.DataFrame(
            {
                "sample_id": splits["test"].sample_ids,
                "true_class": splits["test"].operating_classes,
                "true_class_index": y_cls_test,
                "true_distance_km": [None if np.isnan(d) else round(float(d), 6) for d in y_dist_test],
            }
        )

        ml_variants = [
            (
                "rf_baseline",
                "Random Forest Classifier + RF Distance Regressor",
                rf_probs,
                [rf_path / "model.joblib", reg_path / "model.joblib"],
                lambda w: (rf_clf.predict(w), rf_reg.predict(w)),
            ),
            (
                "svm_baseline",
                "SVM (RBF) Classifier + RF Distance Regressor",
                svm_probs,
                [svm_path / "model.joblib", reg_path / "model.joblib"],
                lambda w: (svm_clf.predict(w), rf_reg.predict(w)),
            ),
            (
                "rf_svm_ensemble_baseline",
                "Soft-Vote RF + SVM Ensemble + RF Distance Regressor",
                ens_probs,
                [rf_path / "model.joblib", svm_path / "model.joblib", reg_path / "model.joblib"],
                lambda w: (0.5 * rf_clf.predict_proba(w) + 0.5 * svm_clf.predict_proba(w), rf_reg.predict(w)),
            ),
        ]

        dist_cfg = DistanceRangeConfig(
            cable_length_km=splits["test"].cable_length_km,
            num_bins=cfg.distance_range_bins,
        )

        for name, desc, probs, art_files, infer_fn in ml_variants:
            y_cls_pred = np.argmax(probs, axis=-1).astype(np.int64)
            cls_rep: ClassificationMetricsReport = compute_classification_metrics(
                model_name=name,
                split_name="test",
                y_true=y_cls_test,
                y_pred=y_cls_pred,
            )
            reg_rep: RegressionMetricsReport = compute_regression_metrics(
                model_name=name,
                split_name="test",
                y_true_distance_km=y_dist_test,
                y_pred_distance_km=reg_pred_raw,
                y_class=y_cls_test,
            )

            true_fault = (y_cls_test != HEALTHY_CLASS_INDEX) & (~np.isnan(y_dist_test))
            joint_fault = true_fault & (y_cls_pred != HEALTHY_CLASS_INDEX)
            e2e_mae: float | None = None
            if np.any(joint_fault):
                e2e_mae = compute_regression_metrics(
                    model_name=name,
                    split_name="test",
                    y_true_distance_km=y_dist_test[joint_fault],
                    y_pred_distance_km=reg_pred_raw[joint_fault],
                    y_class=y_cls_test[joint_fault],
                ).mae_km

            hr_rep, hl_rep, fd_rep = _evaluate_binary_slice(
                model_name=name,
                y_cls_true=y_cls_test,
                y_cls_pred=y_cls_pred,
                cls_probs=probs,
            )
            eff = benchmark_ml_baseline(
                model_name=name,
                complexity_note=desc,
                artifact_paths=art_files,
                sample_waveforms=x_test,
                predict_fn=infer_fn,
            )

            confusion_matrices[name] = cls_rep.confusion_matrix
            high_r_reports[name] = hr_rep
            health_reports[name] = hl_rep
            fault_det_reports[name] = fd_rep
            distance_preds_for_plot[name] = reg_pred_raw
            efficiency_records.append(eff)

            range_rows = evaluate_errors_by_distance_range(
                model_name=name,
                y_true_distance_km=y_dist_test,
                y_pred_distance_km=reg_pred_raw,
                y_class=y_cls_test,
                config=dist_cfg,
            )
            all_range_rows.extend(range_rows)

            row_summary = ModelComparisonSummary(
                model_name=name,
                model_family="traditional_ml",
                description=desc,
                high_r_eval_source="6_class_derived",
                health_eval_source="6_class_derived",
                accuracy=cls_rep.accuracy,
                balanced_accuracy=cls_rep.balanced_accuracy,
                macro_precision=cls_rep.macro_precision,
                macro_recall=cls_rep.macro_recall,
                macro_f1=cls_rep.macro_f1,
                weighted_f1=cls_rep.weighted_f1,
                mae_km=reg_rep.mae_km,
                rmse_km=reg_rep.rmse_km,
                r2_score=reg_rep.r2_score,
                max_error_km=reg_rep.max_error_km,
                median_abs_error_km=reg_rep.median_abs_error_km,
                e2e_mae_km=e2e_mae,
                high_r_precision=hr_rep.precision,
                high_r_recall=hr_rep.recall,
                high_r_f1=hr_rep.f1_score,
                cable_health_precision=hl_rep.precision,
                cable_health_recall=hl_rep.recall,
                cable_health_f1=hl_rep.f1_score,
                fault_detection_precision=fd_rep.precision,
                fault_detection_recall=fd_rep.recall,
                fault_detection_f1=fd_rep.f1_score,
                total_parameters=None,
                artifact_size_mb=eff.artifact_size_mb,
                single_sample_latency_ms=eff.single_sample_latency_ms,
                batch_inference_ms=eff.batch_inference_ms,
            )
            summaries.append(row_summary)
            metrics_lookup[name] = row_summary.model_dump(mode="json")

            pred_table[f"{name}_pred_class"] = [INDEX_TO_CLASS[int(c)].value for c in y_cls_pred]
            pred_table[f"{name}_pred_distance_km"] = np.round(reg_pred_raw, 6)

        # ------------------------------------------------------------------
        # Part B: Deep Learning Architecture Progression & Ablation Variants
        # ------------------------------------------------------------------
        base_dl_cfg = (
            cfg.dl_base_model_config.model_copy(deep=True)
            if cfg.dl_base_model_config is not None
            else MultiTaskModelConfig.from_app_settings(self.settings)
        )
        base_dl_cfg.cable_length_km = splits["train"].cable_length_km
        trainer = MultiTaskTrainer(self.settings)

        for spec in _deep_learning_variant_specs(cfg.include_bilstm_only_ablation):
            v_name = str(spec["name"])
            v_model_cfg = base_dl_cfg.model_copy(
                update={
                    "architecture": v_name,
                    "use_cnn": spec["use_cnn"],
                    "use_bilstm": spec["use_bilstm"],
                    "use_se_attention": spec["use_se_attention"],
                    "use_auxiliary_heads": spec["use_auxiliary_heads"],
                }
            )
            v_loss_cfg = cfg.dl_loss_config.model_copy(
                update={
                    "high_r_weight": (
                        cfg.dl_loss_config.high_r_weight if spec["use_auxiliary_heads"] else 0.0
                    ),
                    "health_weight": (
                        cfg.dl_loss_config.health_weight if spec["use_auxiliary_heads"] else 0.0
                    ),
                }
            )
            v_train_cfg = MultiTaskTrainingConfig(
                experiment_name=v_name,
                dataset_name=cfg.dataset_name,
                dataset_version=cfg.dataset_version,
                waveform_source=cfg.waveform_source,
                standardize_inputs=True,
                epochs=cfg.dl_epochs,
                batch_size=cfg.dl_batch_size,
                learning_rate=cfg.dl_learning_rate,
                weight_decay=cfg.dl_weight_decay,
                early_stopping_patience=cfg.dl_early_stopping_patience,
                enable_tensorboard=cfg.dl_enable_tensorboard,
                evaluate_test_after_training=True,
                random_seed=cfg.random_seed,
                model_config_override=v_model_cfg,
                loss_config=v_loss_cfg,
            )

            dl_report = trainer.run(splits, config=v_train_cfg, output_root=dl_dir)
            assert dl_report.test_evaluation is not None
            te_eval = dl_report.test_evaluation

            ckpt_path = Path(dl_report.saved_paths["best_checkpoint_pt"])
            predictor = load_model_checkpoint(ckpt_path, device=v_model_cfg.device)
            dl_preds = predictor.predict_bundle(
                splits["test"],
                waveform_source=cfg.waveform_source,
                batch_size=cfg.dl_batch_size,
            )

            test_input_std = (
                predictor.standardizer.transform(x_test)
                if predictor.standardizer is not None
                else np.asarray(x_test, dtype=np.float32)
            )
            eff = benchmark_pytorch_model(
                model_name=v_name,
                model=predictor.model,
                checkpoint_path=ckpt_path,
                sample_waveforms_btc=test_input_std,
            )

            cls_rep = te_eval.classification
            reg_rep = te_eval.localization_oracle_masked
            e2e_reg = te_eval.localization_end_to_end.get("regression_metrics")
            e2e_mae = float(e2e_reg["mae_km"]) if isinstance(e2e_reg, dict) else None

            hr_source = (
                "dedicated_auxiliary_head" if spec["use_auxiliary_heads"] else "6_class_derived"
            )
            hl_source = (
                "dedicated_auxiliary_head" if spec["use_auxiliary_heads"] else "6_class_derived"
            )

            confusion_matrices[v_name] = cls_rep.confusion_matrix
            high_r_reports[v_name] = te_eval.high_r_detection
            health_reports[v_name] = te_eval.cable_health_classification
            fault_det_reports[v_name] = te_eval.cable_fault_detection
            distance_preds_for_plot[v_name] = dl_preds.distance_km_raw
            efficiency_records.append(eff)

            range_rows = evaluate_errors_by_distance_range(
                model_name=v_name,
                y_true_distance_km=y_dist_test,
                y_pred_distance_km=dl_preds.distance_km_raw,
                y_class=y_cls_test,
                config=dist_cfg,
            )
            all_range_rows.extend(range_rows)

            row_summary = ModelComparisonSummary(
                model_name=v_name,
                model_family="deep_learning",
                description=spec["description"],
                high_r_eval_source=hr_source,
                health_eval_source=hl_source,
                accuracy=cls_rep.accuracy,
                balanced_accuracy=cls_rep.balanced_accuracy,
                macro_precision=cls_rep.macro_precision,
                macro_recall=cls_rep.macro_recall,
                macro_f1=cls_rep.macro_f1,
                weighted_f1=cls_rep.weighted_f1,
                mae_km=reg_rep.mae_km,
                rmse_km=reg_rep.rmse_km,
                r2_score=reg_rep.r2_score,
                max_error_km=reg_rep.max_error_km,
                median_abs_error_km=reg_rep.median_abs_error_km,
                e2e_mae_km=e2e_mae,
                high_r_precision=te_eval.high_r_detection.precision,
                high_r_recall=te_eval.high_r_detection.recall,
                high_r_f1=te_eval.high_r_detection.f1_score,
                cable_health_precision=te_eval.cable_health_classification.precision,
                cable_health_recall=te_eval.cable_health_classification.recall,
                cable_health_f1=te_eval.cable_health_classification.f1_score,
                fault_detection_precision=te_eval.cable_fault_detection.precision,
                fault_detection_recall=te_eval.cable_fault_detection.recall,
                fault_detection_f1=te_eval.cable_fault_detection.f1_score,
                total_parameters=eff.total_parameters,
                artifact_size_mb=eff.artifact_size_mb,
                single_sample_latency_ms=eff.single_sample_latency_ms,
                batch_inference_ms=eff.batch_inference_ms,
            )
            summaries.append(row_summary)
            metrics_lookup[v_name] = row_summary.model_dump(mode="json")

            pred_table[f"{v_name}_pred_class"] = dl_preds.predicted_class_names
            pred_table[f"{v_name}_pred_distance_km"] = np.round(dl_preds.distance_km_raw, 6)

        # ------------------------------------------------------------------
        # Part C: Ablation Deltas, Paper Audit, Visual Charts, & Exports
        # ------------------------------------------------------------------
        ablation_records = compute_ablation_effects(metrics_lookup)

        num_fault_test = int(np.sum((y_cls_test != HEALTHY_CLASS_INDEX) & (~np.isnan(y_dist_test))))
        paper_report = build_paper_comparison_report(
            [s.model_dump(mode="json") for s in summaries],
            cable_length_km=splits["test"].cable_length_km,
            num_test_samples=len(y_cls_test),
            num_faulted_test_samples=num_fault_test,
            dataset_name=cfg.dataset_name,
            is_dataset_identical=cfg.is_identical_to_paper_dataset,
        )
        findings = _build_scientific_findings(summaries, ablation_records, paper_report)

        # Save CSV artifacts
        summary_csv = csv_dir / "model_comparison_summary.csv"
        high_r_csv = csv_dir / "high_r_comparison.csv"
        health_csv = csv_dir / "cable_health_comparison.csv"
        dist_csv = csv_dir / "distance_range_errors.csv"
        ablation_csv = csv_dir / "ablation_deltas.csv"
        eff_csv = csv_dir / "model_efficiency_benchmark.csv"
        paper_csv = csv_dir / "paper_comparison.csv"
        preds_csv = csv_dir / "test_predictions_all_models.csv"

        pd.DataFrame([s.model_dump(mode="json") for s in summaries]).to_csv(summary_csv, index=False)
        pd.DataFrame([v.model_dump(mode="json") for v in high_r_reports.values()]).to_csv(
            high_r_csv, index=False
        )
        pd.DataFrame([v.model_dump(mode="json") for v in health_reports.values()]).to_csv(
            health_csv, index=False
        )
        pd.DataFrame([r.model_dump(mode="json") for r in all_range_rows]).to_csv(
            dist_csv, index=False
        )
        pd.DataFrame([a.model_dump(mode="json") for a in ablation_records]).to_csv(
            ablation_csv, index=False
        )
        pd.DataFrame([e.model_dump(mode="json") for e in efficiency_records]).to_csv(
            eff_csv, index=False
        )
        pd.DataFrame(
            [p.model_dump(mode="json") for p in paper_report.comparisons]
        ).to_csv(paper_csv, index=False)
        pred_table.to_csv(preds_csv, index=False)

        class_labels = [op.value for op in OPERATING_CLASS_ORDER]
        cm_paths: dict[str, str] = {}
        for m_name, cm_grid in confusion_matrices.items():
            cm_path = csv_dir / f"confusion_matrix_{m_name}.csv"
            pd.DataFrame(cm_grid, index=class_labels, columns=class_labels).to_csv(cm_path)
            cm_paths[m_name] = str(cm_path)

        # Save PNG visualizations
        cm_fig = plot_confusion_matrices_grid(
            confusion_matrices, fig_dir / "confusion_matrices_grid.png"
        )
        dist_scatter_fig = plot_prediction_vs_actual_distance(
            y_true_distance_km=y_dist_test,
            y_class_true=y_cls_test,
            predictions_by_model=distance_preds_for_plot,
            metrics_by_model=metrics_lookup,
            cable_length_km=splits["test"].cable_length_km,
            output_path=fig_dir / "prediction_vs_actual_distance.png",
        )
        dist_range_fig = plot_distance_range_errors(
            all_range_rows, fig_dir / "distance_range_errors.png"
        )
        overview_fig = plot_model_comparison_overview(
            [s.model_dump(mode="json") for s in summaries],
            fig_dir / "model_comparison_overview.png",
        )
        ablation_fig = plot_ablation_contributions(
            ablation_records, fig_dir / "ablation_contributions.png"
        )

        report_json = json_dir / "scientific_comparison_report.json"
        md_report = rep_dir / "scientific_comparison_report.md"
        html_report = rep_dir / "scientific_comparison_report.html"

        saved_paths: dict[str, Any] = {
            "experiment_dir": str(exp_dir),
            "summary_csv": str(summary_csv),
            "high_r_csv": str(high_r_csv),
            "cable_health_csv": str(health_csv),
            "distance_range_errors_csv": str(dist_csv),
            "ablation_deltas_csv": str(ablation_csv),
            "efficiency_csv": str(eff_csv),
            "paper_comparison_csv": str(paper_csv),
            "test_predictions_all_models_csv": str(preds_csv),
            "confusion_matrices_csv": cm_paths,
            "confusion_matrices_grid_png": str(cm_fig),
            "prediction_vs_actual_distance_png": str(dist_scatter_fig),
            "distance_range_errors_png": str(dist_range_fig),
            "model_comparison_overview_png": str(overview_fig),
            "ablation_contributions_png": str(ablation_fig),
            "scientific_comparison_report_json": str(report_json),
            "scientific_comparison_report_md": str(md_report),
            "scientific_comparison_report_html": str(html_report),
        }

        report = ScientificComparisonReport(
            comparison_name=cfg.comparison_name,
            dataset_name=cfg.dataset_name,
            dataset_version=cfg.dataset_version,
            waveform_source_used=resolved_wf_source,
            split_sizes={k: len(splits[k].sample_ids) for k in ("train", "val", "test")},
            split_signature_sha256=split_sig,
            test_sample_ids=list(splits["test"].sample_ids),
            model_summaries=summaries,
            confusion_matrices=confusion_matrices,
            high_r_reports=high_r_reports,
            cable_health_reports=health_reports,
            fault_detection_reports=fault_det_reports,
            distance_range_errors=all_range_rows,
            efficiency_benchmarks=efficiency_records,
            ablation_effects=ablation_records,
            paper_comparison=paper_report,
            empirical_findings=findings,
            saved_paths=saved_paths,
        )

        with report_json.open("w", encoding="utf-8") as handle:
            json.dump(report.model_dump(mode="json"), handle, indent=2)

        _render_markdown_and_html_report(report, md_path=md_report, html_path=html_report)
        logger.info(
            "Phase 10 comparison '%s' complete (%d models evaluated, outputs in %s).",
            cfg.comparison_name,
            len(summaries),
            exp_dir,
        )
        return report
