"""Simulation engine wrappers reusing verified MATLAB/Simulink and Python adapters."""

from data_generation.simulation_engine.base_engine import (
    CHANNEL_NAMES,
    BaseSimulationEngine,
    CableParameters,
    OperatingClass,
    SimulationMetadata,
    SimulationRequest,
    SimulationResult,
    SourceLoadParameters,
)
from data_generation.simulation_engine.matlab_engine import MatlabSimulinkSimulationEngine
from data_generation.simulation_engine.python_engine import (
    PythonCableSimulationEngine,
    select_simulation_engine,
    verify_engine_health,
)

__all__ = [
    "CHANNEL_NAMES",
    "BaseSimulationEngine",
    "CableParameters",
    "MatlabSimulinkSimulationEngine",
    "OperatingClass",
    "PythonCableSimulationEngine",
    "SimulationMetadata",
    "SimulationRequest",
    "SimulationResult",
    "SourceLoadParameters",
    "select_simulation_engine",
    "verify_engine_health",
]
