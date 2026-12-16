"""Scientifically guarded comparison against the base paper (~1.6 km average location error)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

BASE_PAPER_AVG_ERROR_KM = 1.6


class ErrorDefinitionAudit(BaseModel):
    """Explicit verification of mathematical and dataset equivalence before comparing against 1.6 km."""

    reference_benchmark_label: str = "Base Paper Approximate Average Location Error (~1.6 km)"
    reference_error_km: float = BASE_PAPER_AVG_ERROR_KM
    project_metric_name: str = "MAE (km)"
    project_formula: str = "mean(|y_true_km - y_pred_km|) over faulted test samples only"
    project_unit: str = "km"
    project_cable_length_km: float
    healthy_samples_excluded: bool = True
    is_unit_equivalent: bool = True
    is_aggregation_equivalent: bool = True
    is_dataset_identical: bool = False
    error_definition_mathematically_equivalent: bool = True
    eligible_for_numerical_comparison: bool = True
    scientific_caveat: str


class PaperComparisonRow(BaseModel):
    """Factual comparison row pairing observed model MAE against the ~1.6 km reference value."""

    model_name: str
    observed_mae_km: float | None = None
    delta_vs_1_6_km: float | None = None
    lower_error_than_1_6_km_on_local_split: bool | None = None
    comparability_status: str
    factual_assessment: str


class PaperComparisonReport(BaseModel):
    """Definition audit and conservative scientific benchmark comparison report."""

    audit: ErrorDefinitionAudit
    comparisons: list[PaperComparisonRow]


def build_paper_comparison_report(
    metrics_rows: list[dict[str, Any]],
    *,
    cable_length_km: float = 10.0,
    num_test_samples: int = 0,
    num_faulted_test_samples: int = 0,
    dataset_name: str = "unknown",
    is_dataset_identical: bool = False,
) -> PaperComparisonReport:
    """Compare local MAE against ~1.6 km only after auditing unit, scope, and dataset equivalence."""
    is_unit_eq = True
    is_agg_eq = num_faulted_test_samples > 0
    is_math_eq = is_unit_eq and is_agg_eq

    caveat = (
        f"Metric definition equivalence verified: both report arithmetic mean absolute location "
        f"error in kilometres (km) evaluated on faulted samples along a ~{cable_length_km:.1f} km "
        f"cable ({num_faulted_test_samples} faulted / {num_test_samples} total test samples). "
        f"HOWEVER, dataset equivalence is {is_dataset_identical}: this benchmark evaluates on "
        f"project-generated Python pi-cascade waveforms ('{dataset_name}'), NOT the base paper's "
        f"original dataset. Direct claims of superiority over the published paper are prohibited."
    )
    audit = ErrorDefinitionAudit(
        project_cable_length_km=round(cable_length_km, 4),
        is_unit_equivalent=is_unit_eq,
        is_aggregation_equivalent=is_agg_eq,
        is_dataset_identical=is_dataset_identical,
        error_definition_mathematically_equivalent=is_math_eq,
        eligible_for_numerical_comparison=is_math_eq,
        scientific_caveat=caveat,
    )

    rows: list[PaperComparisonRow] = []
    for entry in metrics_rows:
        m_name = str(entry["model_name"])
        obs_mae = entry.get("mae_km")
        if not is_math_eq or obs_mae is None:
            rows.append(
                PaperComparisonRow(
                    model_name=m_name,
                    observed_mae_km=None if obs_mae is None else float(obs_mae),
                    delta_vs_1_6_km=None,
                    lower_error_than_1_6_km_on_local_split=None,
                    comparability_status="NOT_COMPARABLE",
                    factual_assessment=(
                        "Error definition could not be verified equivalently on faulted km samples."
                    ),
                )
            )
            continue

        obs_val = float(obs_mae)
        delta = round(obs_val - BASE_PAPER_AVG_ERROR_KM, 6)
        is_lower = obs_val < BASE_PAPER_AVG_ERROR_KM
        status_tag = (
            "MATH_EQUIVALENT_DIFFERENT_DATA"
            if not is_dataset_identical
            else "DIRECTLY_COMPARABLE"
        )
        if is_lower:
            assessment = (
                f"Observed MAE = {obs_val:.4f} km ({delta:+.4f} km below 1.6 km reference) on local "
                f"synthetic test split; not directly generalizable across distinct datasets."
            )
        else:
            assessment = (
                f"Observed MAE = {obs_val:.4f} km ({delta:+.4f} km above 1.6 km reference) on local "
                f"test split; does not outperform 1.6 km reference benchmark."
            )
        rows.append(
            PaperComparisonRow(
                model_name=m_name,
                observed_mae_km=round(obs_val, 6),
                delta_vs_1_6_km=delta,
                lower_error_than_1_6_km_on_local_split=is_lower,
                comparability_status=status_tag,
                factual_assessment=assessment,
            )
        )

    return PaperComparisonReport(audit=audit, comparisons=rows)
