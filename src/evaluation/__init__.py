"""Phase 10 model comparison, ablation, distance-range analysis, and scientific reporting."""

from src.evaluation.ablation import (
    AblationEffectRecord,
    ModelEfficiencyRecord,
    benchmark_ml_baseline,
    benchmark_pytorch_model,
    compute_ablation_effects,
)
from src.evaluation.comparison import (
    ComparisonExperimentConfig,
    ModelComparisonRunner,
    ModelComparisonSummary,
    ScientificComparisonReport,
)
from src.evaluation.distance_analysis import (
    DistanceRangeConfig,
    DistanceRangeErrorRow,
    evaluate_errors_by_distance_range,
)
from src.evaluation.paper_comparison import (
    BASE_PAPER_AVG_ERROR_KM,
    ErrorDefinitionAudit,
    PaperComparisonReport,
    PaperComparisonRow,
    build_paper_comparison_report,
)
from src.evaluation.visualization import (
    plot_ablation_contributions,
    plot_confusion_matrices_grid,
    plot_distance_range_errors,
    plot_model_comparison_overview,
    plot_prediction_vs_actual_distance,
)

__all__ = [
    "AblationEffectRecord",
    "BASE_PAPER_AVG_ERROR_KM",
    "ComparisonExperimentConfig",
    "DistanceRangeConfig",
    "DistanceRangeErrorRow",
    "ErrorDefinitionAudit",
    "ModelComparisonRunner",
    "ModelComparisonSummary",
    "ModelEfficiencyRecord",
    "PaperComparisonReport",
    "PaperComparisonRow",
    "ScientificComparisonReport",
    "benchmark_ml_baseline",
    "benchmark_pytorch_model",
    "build_paper_comparison_report",
    "compute_ablation_effects",
    "evaluate_errors_by_distance_range",
    "plot_ablation_contributions",
    "plot_confusion_matrices_grid",
    "plot_distance_range_errors",
    "plot_model_comparison_overview",
    "plot_prediction_vs_actual_distance",
]
