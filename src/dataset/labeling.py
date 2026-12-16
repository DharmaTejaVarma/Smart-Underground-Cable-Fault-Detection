"""Scenario class and fault-distance labeling with strict physical invariant checks."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from src.core.exceptions import DomainValidationError
from src.simulation.base import OperatingClass

PhaseLiteral = Literal["A", "B", "C"]

OPERATING_CLASS_ORDER: tuple[OperatingClass, ...] = (
    OperatingClass.HEALTHY,
    OperatingClass.LG,
    OperatingClass.LL,
    OperatingClass.LLG,
    OperatingClass.LLL,
    OperatingClass.HIGH_R,
)

CLASS_TO_INDEX: dict[OperatingClass, int] = {
    op_class: idx for idx, op_class in enumerate(OPERATING_CLASS_ORDER)
}

INDEX_TO_CLASS: dict[int, OperatingClass] = {
    idx: op_class for idx, op_class in enumerate(OPERATING_CLASS_ORDER)
}

FAULT_PHASE_OPTIONS: dict[OperatingClass, tuple[tuple[PhaseLiteral, ...], ...]] = {
    OperatingClass.HEALTHY: ((),),
    OperatingClass.LG: (("A",), ("B",), ("C",)),
    OperatingClass.LL: (("A", "B"), ("B", "C"), ("C", "A")),
    OperatingClass.LLG: (("A", "B"), ("B", "C"), ("C", "A")),
    OperatingClass.LLL: (("A", "B", "C"),),
    OperatingClass.HIGH_R: (("A",), ("B",), ("C",)),
}


def class_to_index(operating_class: OperatingClass) -> int:
    """Return canonical integer class label (0..5) for an operating class."""
    return CLASS_TO_INDEX[operating_class]


def index_to_class(class_index: int) -> OperatingClass:
    """Resolve canonical integer class index back to OperatingClass."""
    if class_index not in INDEX_TO_CLASS:
        raise DomainValidationError(
            f"Unknown class index '{class_index}'. Expected one of {sorted(INDEX_TO_CLASS)}."
        )
    return INDEX_TO_CLASS[class_index]


def compute_phase_mask(fault_phases: tuple[PhaseLiteral, ...]) -> tuple[int, int, int]:
    """Return binary (A, B, C) phase participation mask."""
    phase_set = set(fault_phases)
    return (int("A" in phase_set), int("B" in phase_set), int("C" in phase_set))


def format_fault_subtype(
    operating_class: OperatingClass,
    fault_phases: tuple[PhaseLiteral, ...],
) -> str:
    """Construct human-readable fault subtype label (e.g., LG_A, LL_AB, HEALTHY)."""
    if operating_class == OperatingClass.HEALTHY or not fault_phases:
        return OperatingClass.HEALTHY.value
    return f"{operating_class.value}_{''.join(fault_phases)}"


class ScenarioLabel(BaseModel):
    """Ground-truth classification and localization labels for a synthetic scenario."""

    operating_class: OperatingClass
    class_index: int = Field(ge=0, le=len(OPERATING_CLASS_ORDER) - 1)
    is_faulted: bool
    fault_phases: tuple[PhaseLiteral, ...]
    phase_mask: tuple[int, int, int]
    fault_subtype: str
    fault_location_km: float | None = None
    normalized_fault_location: float | None = None
    fault_resistance_ohm: float | None = None
    ground_resistance_ohm: float | None = None

    @model_validator(mode="after")
    def validate_label_invariants(self) -> ScenarioLabel:
        expected_idx = CLASS_TO_INDEX[self.operating_class]
        if self.class_index != expected_idx:
            raise ValueError(
                f"class_index ({self.class_index}) does not match operating_class "
                f"'{self.operating_class.value}' (expected {expected_idx})."
            )

        if len(tuple(dict.fromkeys(self.fault_phases))) != len(self.fault_phases):
            raise ValueError("fault_phases must not contain duplicate phases.")

        expected_mask = compute_phase_mask(self.fault_phases)
        if self.phase_mask != expected_mask:
            raise ValueError(
                f"phase_mask {self.phase_mask} does not match fault_phases {self.fault_phases}."
            )

        if self.operating_class == OperatingClass.HEALTHY:
            if self.is_faulted:
                raise ValueError("HEALTHY scenario must have is_faulted=False.")
            if self.fault_phases:
                raise ValueError("HEALTHY scenario must not specify fault_phases.")
            if self.fault_location_km is not None or self.normalized_fault_location is not None:
                raise ValueError("HEALTHY scenario must have null fault_location_km.")
            if self.fault_resistance_ohm is not None or self.ground_resistance_ohm is not None:
                raise ValueError("HEALTHY scenario must have null fault_resistance_ohm.")
            return self

        # Faulted scenario invariants
        if not self.is_faulted:
            raise ValueError(f"Faulted class '{self.operating_class.value}' must have is_faulted=True.")

        expected_counts = {
            OperatingClass.LG: (1,),
            OperatingClass.LL: (2,),
            OperatingClass.LLG: (2,),
            OperatingClass.LLL: (3,),
            OperatingClass.HIGH_R: (1, 2, 3),
        }
        allowed = expected_counts[self.operating_class]
        if len(self.fault_phases) not in allowed:
            raise ValueError(
                f"Operating class '{self.operating_class.value}' requires {allowed} fault phase(s), "
                f"got {self.fault_phases}."
            )

        if self.fault_location_km is None or self.fault_location_km <= 0.0:
            raise ValueError("Faulted scenario requires positive non-null fault_location_km.")
        if self.normalized_fault_location is None or not (0.0 < self.normalized_fault_location < 1.0):
            raise ValueError(
                "Faulted scenario requires normalized_fault_location strictly inside (0.0, 1.0)."
            )
        if self.fault_resistance_ohm is None or self.fault_resistance_ohm <= 0.0:
            raise ValueError("Faulted scenario requires positive non-null fault_resistance_ohm.")
        if self.operating_class == OperatingClass.LLG:
            if self.ground_resistance_ohm is None or self.ground_resistance_ohm <= 0.0:
                raise ValueError("LLG scenario requires positive non-null ground_resistance_ohm.")
        elif self.ground_resistance_ohm is not None:
            raise ValueError(
                f"ground_resistance_ohm is only valid for LLG faults, got {self.ground_resistance_ohm} "
                f"for {self.operating_class.value}."
            )

        return self


def assign_scenario_label(
    *,
    operating_class: OperatingClass,
    cable_length_km: float,
    fault_phases: tuple[PhaseLiteral, ...] = (),
    fault_location_km: float | None = None,
    fault_resistance_ohm: float | None = None,
    ground_resistance_ohm: float | None = None,
) -> ScenarioLabel:
    """Create and strictly validate a ScenarioLabel for a healthy or faulted cable scenario."""
    if cable_length_km <= 0.0:
        raise DomainValidationError("cable_length_km must be positive when assigning labels.")

    if operating_class == OperatingClass.HEALTHY:
        if fault_location_km is not None or fault_resistance_ohm is not None:
            raise DomainValidationError(
                "HEALTHY scenarios must use null fault_location_km and fault_resistance_ohm.",
                details={
                    "fault_location_km": fault_location_km,
                    "fault_resistance_ohm": fault_resistance_ohm,
                },
            )
        if fault_phases:
            raise DomainValidationError(
                "HEALTHY scenarios must not specify fault_phases.",
                details={"fault_phases": list(fault_phases)},
            )
        norm_loc = None
    else:
        if fault_location_km is None:
            raise DomainValidationError(
                f"Faulted class '{operating_class.value}' requires fault_location_km."
            )
        if not (0.0 < fault_location_km < cable_length_km):
            raise DomainValidationError(
                f"fault_location_km ({fault_location_km}) must satisfy 0 < d < {cable_length_km}.",
                details={"fault_location_km": fault_location_km, "cable_length_km": cable_length_km},
            )
        if fault_resistance_ohm is None or fault_resistance_ohm <= 0.0:
            raise DomainValidationError(
                f"Faulted class '{operating_class.value}' requires positive fault_resistance_ohm."
            )
        norm_loc = round(fault_location_km / cable_length_km, 8)
        if operating_class == OperatingClass.LLG and ground_resistance_ohm is None:
            ground_resistance_ohm = fault_resistance_ohm

    try:
        return ScenarioLabel(
            operating_class=operating_class,
            class_index=class_to_index(operating_class),
            is_faulted=operating_class != OperatingClass.HEALTHY,
            fault_phases=fault_phases,
            phase_mask=compute_phase_mask(fault_phases),
            fault_subtype=format_fault_subtype(operating_class, fault_phases),
            fault_location_km=fault_location_km,
            normalized_fault_location=norm_loc,
            fault_resistance_ohm=fault_resistance_ohm,
            ground_resistance_ohm=(
                ground_resistance_ohm if operating_class == OperatingClass.LLG else None
            ),
        )
    except ValidationError as exc:
        first_msg = exc.errors()[0]["msg"] if exc.errors() else str(exc)
        raise DomainValidationError(
            f"Invalid scenario label combination: {first_msg}",
            details=exc.errors(),
        ) from exc
