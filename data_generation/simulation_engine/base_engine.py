"""Abstract simulation engine interface and shared cable fault schemas."""

from src.simulation.base import (
    CHANNEL_NAMES,
    DEFAULT_PHASES_BY_CLASS,
    PHASE_NAMES,
    BaseSimulationEngine,
    CableParameters,
    OperatingClass,
    SimulationMetadata,
    SimulationRequest,
    SimulationResult,
    SourceLoadParameters,
)

__all__ = [
    "CHANNEL_NAMES",
    "DEFAULT_PHASES_BY_CLASS",
    "PHASE_NAMES",
    "BaseSimulationEngine",
    "CableParameters",
    "OperatingClass",
    "SimulationMetadata",
    "SimulationRequest",
    "SimulationResult",
    "SourceLoadParameters",
]
