"""Shared-split baseline training and evaluation pipeline saving artifacts to experiments/results/."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.core.config import AppSettings, get_settings
from src.core.exceptions import DomainValidationError
from src.core.logging import get_logger
from src.dataset.labeling import INDEX_TO_CLASS, OPERATING_CLASS_ORDER
from src.dataset.loader import DatasetLoader, ManagedDatasetBundle
from src.db.repositories import ModelArtifactRepository
from src.db.schemas import ModelArtifactCreate
from src.models.baseline.evaluation import (
    ClassificationMetricsReport,
    RegressionMetricsReport,
)
from src.models.baseline.features import FeatureExtractionConfig, WaveformFeatureExtractor
from src.models.baseline.random_forest import (
    RandomForestClassifierConfig,
    RandomForestFaultClassifier,
)
from src.models.baseline.rf_regressor import (
    RandomForestDistanceRegressor,
    RandomForestRegressorConfig,
)
from src.models.baseline.svm import SVMFaultClassifier, SVMFaultClassifierConfig

logger = get_logger("models.baseline.pipeline")

BASE_PAPER_DISCLAIMER = (
    "Baseline metrics are evaluated on this project's synthetic Python pi-cascade dataset and "
    "scenario-grouped split. They do NOT reproduce the base paper's original dataset or exact "
    "published numbers unless identical source data and evaluation protocols are used."
)


class BaselineExperimentConfig(BaseModel):
    """Unified configuration for training and evaluating all three ML baseline models."""

    experiment_name: str = Field(min_length=1, max_length=120, default="baseline_benchmark")
    dataset_name: str = "cable_fault_dataset"
    dataset_version: str = "v1.0.0"
    feature_config: FeatureExtractionConfig = Field(default_factory=FeatureExtractionConfig)
    rf_classifier: RandomForestClassifierConfig = Field(default_factory=RandomForestClassifierConfig)
    svm_classifier: SVMFaultClassifierConfig = Field(default_factory=SVMFaultClassifierConfig)
    rf_regressor: RandomForestRegressorConfig = Field(default_factory=RandomForestRegressorConfig)


class BaselineExperimentReport(BaseModel):
    """Comprehensive saved report comparing RF, SVM, and RF distance regressor on shared splits."""

    experiment_name: str
    dataset_name: str
    dataset_version: str
    split_sizes: dict[str, int]
    split_signature_sha256: str
    num_features: int
    feature_names: list[str]
    classification_results: dict[str, dict[str, ClassificationMetricsReport]]
    regression_results: dict[str, RegressionMetricsReport]
    two_stage_localization_test: dict[str, Any]
    top_rf_classifier_features: list[dict[str, float | str]]
    saved_paths: dict[str, Any]
    disclaimer: str = BASE_PAPER_DISCLAIMER
    registered_in_sqlite: bool = False
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


def _select_waveform_array(bundle: ManagedDatasetBundle) -> np.ndarray:
    """Prefer physical raw/unnormalized waveforms for statistical/FFT/impedance features."""
    if bundle.X_raw is not None:
        return bundle.X_raw
    if bundle.X_processed is not None:
        return bundle.X_processed
    raise DomainValidationError(
        f"Split '{bundle.dataset_name}' contains neither raw nor processed waveforms."
    )


def _compute_split_signature(splits: dict[str, ManagedDatasetBundle]) -> str:
    payload = {s: splits[s].sample_ids for s in ("train", "val", "test")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


class BaselineBenchmarkRunner:
    """Trains and evaluates RF, SVM, and RF Regressor on identical scenario-level splits."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()

    @staticmethod
    def load_splits_from_release(release_dir: Path) -> dict[str, ManagedDatasetBundle]:
        """Load train/val/test ManagedDatasetBundles from a Phase 6 versioned release folder."""
        loader = DatasetLoader()
        splits: dict[str, ManagedDatasetBundle] = {}
        for split_name in ("train", "val", "test"):
            sp_dir = release_dir / "splits" / split_name
            if not sp_dir.exists():
                raise DomainValidationError(
                    f"Missing split directory '{split_name}' in release {release_dir}."
                )
            splits[split_name] = loader.load_raw(sp_dir, dataset_name=f"{release_dir.name}_{split_name}")
        return splits

    def run(
        self,
        splits: dict[str, ManagedDatasetBundle],
        *,
        config: BaselineExperimentConfig | None = None,
        output_root: Path | None = None,
        db_session: Session | None = None,
    ) -> BaselineExperimentReport:
        """Train RF, SVM, and RF Regressor on train split and evaluate on val and test splits."""
        for required in ("train", "val", "test"):
            if required not in splits or len(splits[required].sample_ids) == 0:
                raise DomainValidationError(
                    f"Shared splits must contain non-empty '{required}' split."
                )

        # Ensure disjoint sample IDs across train, val, and test.
        tr_ids = set(splits["train"].sample_ids)
        va_ids = set(splits["val"].sample_ids)
        te_ids = set(splits["test"].sample_ids)
        if not (tr_ids.isdisjoint(va_ids) and tr_ids.isdisjoint(te_ids) and va_ids.isdisjoint(te_ids)):
            raise DomainValidationError("Sample ID overlap detected between train/val/test splits.")

        cfg = config or BaselineExperimentConfig(
            dataset_name=splits["train"].dataset_name,
            dataset_version=splits["train"].dataset_version,
            feature_config=FeatureExtractionConfig(
                sampling_rate_hz=splits["train"].sampling_rate_hz,
                nominal_frequency_hz=self.settings.cable.nominal_frequency_hz,
            ),
        )
        # Synchronize shared feature config across all three models.
        cfg.rf_classifier.feature_config = cfg.feature_config
        cfg.svm_classifier.feature_config = cfg.feature_config
        cfg.rf_regressor.feature_config = cfg.feature_config
        cfg.rf_regressor.cable_length_km = splits["train"].cable_length_km

        extractor = WaveformFeatureExtractor(cfg.feature_config)
        features: dict[str, np.ndarray] = {}
        for split_name in ("train", "val", "test"):
            wf = _select_waveform_array(splits[split_name])
            features[split_name] = extractor.extract_batch(wf)

        # Train models strictly on train split features.
        rf_clf = RandomForestFaultClassifier(cfg.rf_classifier).fit_from_features(
            features["train"], splits["train"].y_class
        )
        svm_clf = SVMFaultClassifier(cfg.svm_classifier).fit_from_features(
            features["train"], splits["train"].y_class
        )
        rf_reg = RandomForestDistanceRegressor(cfg.rf_regressor).fit_from_features(
            features["train"],
            splits["train"].y_distance_km,
            y_class=splits["train"].y_class,
        )

        # Evaluate on val & test splits.
        rf_preds: dict[str, np.ndarray] = {}
        svm_preds: dict[str, np.ndarray] = {}
        cls_results: dict[str, dict[str, ClassificationMetricsReport]] = {
            "random_forest_classifier": {},
            "svm_classifier": {},
        }
        reg_results: dict[str, RegressionMetricsReport] = {}
        reg_preds_oracle: dict[str, np.ndarray] = {}

        for split_name in ("val", "test"):
            sp = splits[split_name]
            rf_p, rf_rep = rf_clf.evaluate_from_features(
                features[split_name], sp.y_class, split_name=split_name
            )
            svm_p, svm_rep = svm_clf.evaluate_from_features(
                features[split_name], sp.y_class, split_name=split_name
            )
            reg_p, reg_rep = rf_reg.evaluate_from_features(
                features[split_name],
                sp.y_distance_km,
                y_class=sp.y_class,
                split_name=split_name,
            )
            rf_preds[split_name] = rf_p
            svm_preds[split_name] = svm_p
            reg_preds_oracle[split_name] = reg_p
            cls_results["random_forest_classifier"][split_name] = rf_rep
            cls_results["svm_classifier"][split_name] = svm_rep
            reg_results[split_name] = reg_rep

        # Evaluate realistic two-stage Healthy-masked localization on test set using RF classifier.
        two_stage_rf = rf_reg.evaluate_with_classifier_mask(
            features["test"],
            splits["test"].y_distance_km,
            splits["test"].y_class,
            rf_preds["test"],
            split_name="test",
        )
        two_stage_preds = two_stage_rf.pop("predictions_km")

        # Persist all outputs to experiments/results/<experiment_name>/
        base_out = output_root or self.settings.resolve_path(self.settings.model.experiments_dir)
        exp_dir = base_out / cfg.experiment_name
        models_dir = exp_dir / "models"
        reports_dir = exp_dir / "reports"
        models_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)

        rf_dir = models_dir / "random_forest_classifier"
        svm_dir = models_dir / "svm_classifier"
        reg_dir = models_dir / "rf_distance_regressor"
        rf_clf.save(rf_dir)
        svm_clf.save(svm_dir)
        rf_reg.save(reg_dir)

        feat_cfg_path = exp_dir / "feature_extraction_config.json"
        extractor.save_config(feat_cfg_path)

        split_sig = _compute_split_signature(splits)
        split_ref_path = exp_dir / "split_reference.json"
        with split_ref_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "dataset_name": cfg.dataset_name,
                    "dataset_version": cfg.dataset_version,
                    "split_signature_sha256": split_sig,
                    "split_sizes": {k: len(splits[k].sample_ids) for k in ("train", "val", "test")},
                    "sample_ids": {k: splits[k].sample_ids for k in ("train", "val", "test")},
                },
                handle,
                indent=2,
            )

        # Save classification comparison & confusion matrix CSVs.
        class_labels = [op.value for op in OPERATING_CLASS_ORDER]
        cmp_rows = []
        for model_key, split_dict in cls_results.items():
            for split_name, rep in split_dict.items():
                cmp_rows.append(
                    {
                        "model": model_key,
                        "split": split_name,
                        "num_samples": rep.num_samples,
                        "accuracy": rep.accuracy,
                        "balanced_accuracy": rep.balanced_accuracy,
                        "macro_precision": rep.macro_precision,
                        "macro_recall": rep.macro_recall,
                        "macro_f1": rep.macro_f1,
                        "weighted_f1": rep.weighted_f1,
                    }
                )
        cmp_csv = reports_dir / "classification_comparison.csv"
        pd.DataFrame(cmp_rows).to_csv(cmp_csv, index=False)

        cm_rf_csv = reports_dir / "confusion_matrix_rf_test.csv"
        pd.DataFrame(
            cls_results["random_forest_classifier"]["test"].confusion_matrix,
            index=class_labels,
            columns=class_labels,
        ).to_csv(cm_rf_csv)

        cm_svm_csv = reports_dir / "confusion_matrix_svm_test.csv"
        pd.DataFrame(
            cls_results["svm_classifier"]["test"].confusion_matrix,
            index=class_labels,
            columns=class_labels,
        ).to_csv(cm_svm_csv)

        # Save test regression prediction CSV (preserving null for Healthy samples).
        test_bundle = splits["test"]
        pred_rows = []
        for i, sid in enumerate(test_bundle.sample_ids):
            true_d = test_bundle.y_distance_km[i]
            oracle_p = reg_preds_oracle["test"][i]
            e2e_p = two_stage_preds[i]
            pred_rows.append(
                {
                    "sample_id": sid,
                    "true_class": test_bundle.operating_classes[i],
                    "rf_pred_class": INDEX_TO_CLASS[int(rf_preds["test"][i])].value,
                    "svm_pred_class": INDEX_TO_CLASS[int(svm_preds["test"][i])].value,
                    "true_distance_km": None if np.isnan(true_d) else round(float(true_d), 6),
                    "rf_pred_distance_km_oracle_masked": (
                        None if np.isnan(oracle_p) else round(float(oracle_p), 6)
                    ),
                    "rf_pred_distance_km_end_to_end": (
                        None if np.isnan(e2e_p) else round(float(e2e_p), 6)
                    ),
                }
            )
        reg_pred_csv = reports_dir / "regression_predictions_test.csv"
        pd.DataFrame(pred_rows).to_csv(reg_pred_csv, index=False)

        saved_paths: dict[str, Any] = {
            "experiment_dir": str(exp_dir),
            "feature_extraction_config_json": str(feat_cfg_path),
            "split_reference_json": str(split_ref_path),
            "models": {
                "random_forest_classifier": str(rf_dir),
                "svm_classifier": str(svm_dir),
                "rf_distance_regressor": str(reg_dir),
            },
            "classification_comparison_csv": str(cmp_csv),
            "confusion_matrix_rf_test_csv": str(cm_rf_csv),
            "confusion_matrix_svm_test_csv": str(cm_svm_csv),
            "regression_predictions_test_csv": str(reg_pred_csv),
        }

        registered_sqlite = False
        if db_session is not None:
            m_repo = ModelArtifactRepository(db_session)
            ver_tag = f"{cfg.experiment_name}_{cfg.dataset_version}"
            artifacts_to_reg = [
                (
                    "baseline_rf_classifier",
                    "random_forest",
                    str(rf_dir / "model.joblib"),
                    cfg.rf_classifier.model_dump(mode="json", exclude={"feature_config"}),
                    cls_results["random_forest_classifier"]["test"].model_dump(mode="json"),
                ),
                (
                    "baseline_svm_classifier",
                    "svm_rbf",
                    str(svm_dir / "model.joblib"),
                    cfg.svm_classifier.model_dump(mode="json", exclude={"feature_config"}),
                    cls_results["svm_classifier"]["test"].model_dump(mode="json"),
                ),
                (
                    "baseline_rf_regressor",
                    "random_forest_regressor",
                    str(reg_dir / "model.joblib"),
                    cfg.rf_regressor.model_dump(mode="json", exclude={"feature_config"}),
                    reg_results["test"].model_dump(mode="json"),
                ),
            ]
            for name, arch, path_str, hparams, metrics in artifacts_to_reg:
                if m_repo.get_by_name_version(name, ver_tag) is None:
                    m_repo.create_from_schema(
                        ModelArtifactCreate(
                            name=name,
                            version=ver_tag,
                            architecture=arch,
                            framework="scikit-learn",
                            artifact_path=path_str,
                            hyperparameters_json=hparams,
                            metrics_json=metrics,
                            is_production=False,
                        )
                    )
            registered_sqlite = True

        report = BaselineExperimentReport(
            experiment_name=cfg.experiment_name,
            dataset_name=cfg.dataset_name,
            dataset_version=cfg.dataset_version,
            split_sizes={k: len(splits[k].sample_ids) for k in ("train", "val", "test")},
            split_signature_sha256=split_sig,
            num_features=len(extractor.feature_names),
            feature_names=extractor.feature_names,
            classification_results=cls_results,
            regression_results=reg_results,
            two_stage_localization_test=two_stage_rf,
            top_rf_classifier_features=rf_clf.top_feature_importances(top_k=15),
            saved_paths=saved_paths,
            registered_in_sqlite=registered_sqlite,
        )

        report_json = reports_dir / "baseline_evaluation_report.json"
        saved_paths["baseline_evaluation_report_json"] = str(report_json)
        report.saved_paths = saved_paths
        with report_json.open("w", encoding="utf-8") as handle:
            json.dump(report.model_dump(mode="json"), handle, indent=2)

        logger.info(
            "Baseline benchmark '%s' finished: RF_acc=%.4f, SVM_acc=%.4f, RF_reg_MAE=%.4f km",
            cfg.experiment_name,
            cls_results["random_forest_classifier"]["test"].accuracy,
            cls_results["svm_classifier"]["test"].accuracy,
            reg_results["test"].mae_km,
        )
        return report
