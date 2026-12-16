"""API endpoints for Phase 10 model comparison and scientific evaluation."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.api.dependencies import get_app_settings
from src.core.config import AppSettings
from src.evaluation import ScientificComparisonReport
from src.services import EvaluationService

router = APIRouter(prefix="/api/v1/evaluation", tags=["Scientific Evaluation"])


class ComparisonRunApiRequest(BaseModel):
    """HTTP payload to execute full Phase 10 comparison across baselines and deep models."""

    release_dir: str = Field(min_length=1)
    comparison_name: str = Field(default="api_scientific_comparison", min_length=1, max_length=120)
    dl_epochs: int = Field(default=10, ge=1, le=300)
    dl_batch_size: int = Field(default=16, ge=1, le=256)
    dl_learning_rate: float = Field(default=1e-3, gt=0.0)
    rf_n_estimators: int = Field(default=100, ge=10, le=1000)
    svm_c: float = Field(default=10.0, gt=0.0)
    random_seed: int = Field(default=42, ge=0)


@router.post(
    "/compare",
    response_model=ScientificComparisonReport,
    status_code=status.HTTP_200_OK,
    summary="Run Fair Model Comparison, Ablations, and Scientific Report Generation",
)
def run_scientific_comparison(
    payload: ComparisonRunApiRequest,
    settings: AppSettings = Depends(get_app_settings),
) -> ScientificComparisonReport:
    """Train and evaluate RF/SVM baselines and deep learning variants on identical splits."""
    return EvaluationService(settings).run_comparison(
        release_dir=payload.release_dir,
        comparison_name=payload.comparison_name,
        dl_epochs=payload.dl_epochs,
        dl_batch_size=payload.dl_batch_size,
        dl_learning_rate=payload.dl_learning_rate,
        rf_n_estimators=payload.rf_n_estimators,
        svm_c=payload.svm_c,
        random_seed=payload.random_seed,
    )


@router.get("/experiments", summary="List Saved Experiments & Reports")
def list_evaluation_experiments(
    settings: AppSettings = Depends(get_app_settings),
) -> dict[str, Any]:
    """Discover saved DL training evaluations, ML baseline reports, and Phase 10 comparisons."""
    return EvaluationService(settings).list_experiments()


@router.get("/metrics/{experiment_name}", summary="Retrieve Model Evaluation Metrics")
def get_evaluation_metrics(
    experiment_name: str,
    settings: AppSettings = Depends(get_app_settings),
) -> dict[str, Any]:
    """Retrieve saved evaluation metrics for a trained model, baseline, or comparison."""
    return EvaluationService(settings).get_model_metrics(experiment_name)


@router.get("/reports", summary="List Scientific Comparison Reports")
def list_comparison_reports(
    settings: AppSettings = Depends(get_app_settings),
) -> list[dict[str, Any]]:
    """List saved Phase 10 scientific comparison reports."""
    return EvaluationService(settings).list_experiments()["comparisons"]


@router.get("/reports/{comparison_name}", summary="Retrieve Scientific Comparison Report")
def get_comparison_report(
    comparison_name: str,
    settings: AppSettings = Depends(get_app_settings),
) -> dict[str, Any]:
    """Retrieve complete JSON and Markdown scientific comparison report."""
    return EvaluationService(settings).get_comparison_report(comparison_name)


@router.get("/confusion-matrices/{experiment_name}", summary="Retrieve Confusion Matrices")
def get_confusion_matrices(
    experiment_name: str,
    settings: AppSettings = Depends(get_app_settings),
) -> dict[str, Any]:
    """Retrieve 6x6 confusion matrices and operating class labels for an experiment or comparison."""
    return EvaluationService(settings).get_confusion_matrices(experiment_name)


@router.get("/figures/{comparison_name}/{figure_name}", summary="Retrieve Evaluation Figure Image")
def get_evaluation_figure(
    comparison_name: str,
    figure_name: str,
    settings: AppSettings = Depends(get_app_settings),
) -> FileResponse:
    """Serve saved PNG chart figure from a scientific comparison directory."""
    path = EvaluationService(settings).get_figure_path(comparison_name, figure_name)
    return FileResponse(path, media_type="image/png")
