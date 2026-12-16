"""Service layer for model metrics, confusion matrices, and Phase 10 scientific comparison reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.core.config import AppSettings, get_settings
from src.core.exceptions import NotFoundError
from src.dataset.labeling import OPERATING_CLASS_ORDER
from src.evaluation import (
    ComparisonExperimentConfig,
    ModelComparisonRunner,
    ScientificComparisonReport,
)
from src.models.deep_learning import load_approved_splits


class EvaluationService:
    """Reads persisted model evaluation metrics, confusion matrices, figures, and comparison reports."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()

    def _experiments_root(self) -> Path:
        return self.settings.resolve_path(self.settings.model.experiments_dir)

    def list_experiments(self) -> dict[str, list[dict[str, Any]]]:
        """Discover saved deep learning runs, baseline benchmarks, and Phase 10 comparison reports."""
        root = self._experiments_root()
        dl_runs: list[dict[str, Any]] = []
        baselines: list[dict[str, Any]] = []
        comparisons: list[dict[str, Any]] = []

        if not root.exists():
            return {"deep_learning": dl_runs, "baselines": baselines, "comparisons": comparisons}

        for entry in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not entry.is_dir() or entry.name.startswith("_"):
                continue
            if (entry / "reports" / "training_report.json").exists():
                dl_runs.append(
                    {
                        "name": entry.name,
                        "report_path": str(entry / "reports" / "training_report.json"),
                    }
                )
            elif (entry / "reports" / "baseline_evaluation_report.json").exists():
                baselines.append(
                    {
                        "name": entry.name,
                        "report_path": str(entry / "reports" / "baseline_evaluation_report.json"),
                    }
                )
            elif (entry / "json" / "scientific_comparison_report.json").exists():
                comparisons.append(
                    {
                        "name": entry.name,
                        "report_json": str(entry / "json" / "scientific_comparison_report.json"),
                        "report_md": str(entry / "report" / "scientific_comparison_report.md"),
                        "report_html": str(entry / "report" / "scientific_comparison_report.html"),
                    }
                )

        return {"deep_learning": dl_runs, "baselines": baselines, "comparisons": comparisons}

    def get_model_metrics(self, experiment_name: str) -> dict[str, Any]:
        """Retrieve full saved evaluation metrics for a DL run, baseline benchmark, or comparison."""
        base = self._experiments_root() / experiment_name
        dl_rep = base / "reports" / "training_report.json"
        if dl_rep.exists():
            raw = json.loads(dl_rep.read_text(encoding="utf-8"))
            return {
                "kind": "deep_learning",
                "experiment_name": experiment_name,
                "validation_evaluation": raw.get("validation_evaluation"),
                "test_evaluation": raw.get("test_evaluation"),
                "best_epoch": raw.get("best_epoch"),
                "model_parameters": raw.get("model_parameters"),
            }

        bl_rep = base / "reports" / "baseline_evaluation_report.json"
        if bl_rep.exists():
            raw = json.loads(bl_rep.read_text(encoding="utf-8"))
            return {
                "kind": "baseline",
                "experiment_name": experiment_name,
                "classification_results": raw.get("classification_results"),
                "regression_results": raw.get("regression_results"),
                "two_stage_localization_test": raw.get("two_stage_localization_test"),
            }

        cmp_rep = base / "json" / "scientific_comparison_report.json"
        if cmp_rep.exists():
            raw = json.loads(cmp_rep.read_text(encoding="utf-8"))
            return {
                "kind": "scientific_comparison",
                "experiment_name": experiment_name,
                "model_summaries": raw.get("model_summaries"),
                "ablation_effects": raw.get("ablation_effects"),
                "paper_comparison": raw.get("paper_comparison"),
            }

        raise NotFoundError(f"Evaluation metrics not found for experiment '{experiment_name}'.")

    def get_comparison_report(self, comparison_name: str) -> dict[str, Any]:
        """Return full saved Phase 10 ScientificComparisonReport plus Markdown text."""
        base = self._experiments_root() / comparison_name
        json_path = base / "json" / "scientific_comparison_report.json"
        if not json_path.exists():
            raise NotFoundError(f"Comparison report '{comparison_name}' not found.")

        payload = json.loads(json_path.read_text(encoding="utf-8"))
        md_path = base / "report" / "scientific_comparison_report.md"
        payload["markdown_report"] = md_path.read_text(encoding="utf-8") if md_path.exists() else None
        return payload

    def get_confusion_matrices(self, experiment_name: str) -> dict[str, Any]:
        """Extract 6x6 confusion matrices & class labels for a trained experiment or comparison."""
        base = self._experiments_root() / experiment_name
        labels = [op.value for op in OPERATING_CLASS_ORDER]

        cmp_json = base / "json" / "scientific_comparison_report.json"
        if cmp_json.exists():
            raw = json.loads(cmp_json.read_text(encoding="utf-8"))
            return {
                "experiment_name": experiment_name,
                "kind": "scientific_comparison",
                "class_labels": labels,
                "confusion_matrices": raw.get("confusion_matrices", {}),
            }

        dl_rep = base / "reports" / "training_report.json"
        if dl_rep.exists():
            raw = json.loads(dl_rep.read_text(encoding="utf-8"))
            matrices: dict[str, Any] = {}
            if raw.get("validation_evaluation"):
                matrices["val"] = raw["validation_evaluation"]["classification"]["confusion_matrix"]
            if raw.get("test_evaluation"):
                matrices["test"] = raw["test_evaluation"]["classification"]["confusion_matrix"]
            return {
                "experiment_name": experiment_name,
                "kind": "deep_learning",
                "class_labels": labels,
                "confusion_matrices": matrices,
            }

        bl_rep = base / "reports" / "baseline_evaluation_report.json"
        if bl_rep.exists():
            raw = json.loads(bl_rep.read_text(encoding="utf-8"))
            matrices = {}
            for m_key, split_dict in (raw.get("classification_results") or {}).items():
                if isinstance(split_dict, dict) and "test" in split_dict:
                    matrices[m_key] = split_dict["test"]["confusion_matrix"]
            return {
                "experiment_name": experiment_name,
                "kind": "baseline",
                "class_labels": labels,
                "confusion_matrices": matrices,
            }

        raise NotFoundError(f"Confusion matrices not found for '{experiment_name}'.")

    def get_figure_path(self, comparison_name: str, figure_name: str) -> Path:
        """Resolve validated PNG chart path inside an experiment comparison directory."""
        safe_name = Path(figure_name).name
        fig_path = self._experiments_root() / comparison_name / "figures" / safe_name
        if not fig_path.exists():
            raise NotFoundError(f"Figure '{safe_name}' not found under '{comparison_name}'.")
        return fig_path

    def run_comparison(
        self,
        *,
        release_dir: str,
        comparison_name: str,
        dl_epochs: int = 10,
        dl_batch_size: int = 16,
        dl_learning_rate: float = 1e-3,
        rf_n_estimators: int = 100,
        svm_c: float = 10.0,
        random_seed: int = 42,
    ) -> ScientificComparisonReport:
        """Execute full Phase 10 comparison suite on approved shared splits."""
        rel_path = self.settings.resolve_path(release_dir)
        splits = load_approved_splits(rel_path)
        cfg = ComparisonExperimentConfig(
            comparison_name=comparison_name,
            dataset_name=splits["train"].dataset_name,
            dataset_version=splits["train"].dataset_version,
            dl_epochs=dl_epochs,
            dl_batch_size=dl_batch_size,
            dl_learning_rate=dl_learning_rate,
            rf_n_estimators=rf_n_estimators,
            svm_c=svm_c,
            random_seed=random_seed,
        )
        return ModelComparisonRunner(self.settings).run(splits, config=cfg)
