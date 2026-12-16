"""Traditional machine-learning baselines (Random Forest, SVM, RF Distance Regressor)."""

from src.models.baseline.evaluation import (
    ClassificationMetricsReport,
    RegressionMetricsReport,
    compute_classification_metrics,
    compute_regression_metrics,
    filter_faulted_samples,
)
from src.models.baseline.features import (
    FeatureExtractionConfig,
    WaveformFeatureExtractor,
)
from src.models.baseline.pipeline import (
    BASE_PAPER_DISCLAIMER,
    BaselineBenchmarkRunner,
    BaselineExperimentConfig,
    BaselineExperimentReport,
)
from src.models.baseline.random_forest import (
    RandomForestClassifierConfig,
    RandomForestFaultClassifier,
)
from src.models.baseline.rf_regressor import (
    RandomForestDistanceRegressor,
    RandomForestRegressorConfig,
)
from src.models.baseline.svm import (
    SVMFaultClassifier,
    SVMFaultClassifierConfig,
)

__all__ = [
    "BASE_PAPER_DISCLAIMER",
    "BaselineBenchmarkRunner",
    "BaselineExperimentConfig",
    "BaselineExperimentReport",
    "ClassificationMetricsReport",
    "FeatureExtractionConfig",
    "RandomForestClassifierConfig",
    "RandomForestDistanceRegressor",
    "RandomForestFaultClassifier",
    "RandomForestRegressorConfig",
    "RegressionMetricsReport",
    "SVMFaultClassifier",
    "SVMFaultClassifierConfig",
    "WaveformFeatureExtractor",
    "compute_classification_metrics",
    "compute_regression_metrics",
    "filter_faulted_samples",
]
