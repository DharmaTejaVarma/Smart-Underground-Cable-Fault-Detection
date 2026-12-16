"""Underground cable electrical simulation engine (Phase 2)."""

from src.simulation.base import (
    CHANNEL_NAMES,
    DEFAULT_PHASES_BY_CLASS,
    BaseSimulationEngine,
    CableParameters,
    ChannelSummary,
    OperatingClass,
    SimulationMetadata,
    SimulationRequest,
    SimulationResult,
    SourceLoadParameters,
)
from src.simulation.matlab_adapter import MatlabSimulinkSimulationEngine
from src.simulation.python_adapter import PythonCableSimulationEngine
from src.simulation.runner import SimulationService
from src.simulation.validator import SimulationValidator

__all__ = [
    "CHANNEL_NAMES",
    "DEFAULT_PHASES_BY_CLASS",
    "BaseSimulationEngine",
    "CableParameters",
    "ChannelSummary",
    "MatlabSimulinkSimulationEngine",
    "OperatingClass",
    "PythonCableSimulationEngine",
    "SimulationMetadata",
    "SimulationRequest",
    "SimulationResult",
    "SimulationService",
    "SimulationValidator",
]
