"""API router exports."""

from src.api.routes.agent import router as agent_router
from src.api.routes.baselines import router as baselines_router
from src.api.routes.cables import router as cables_router
from src.api.routes.dataset import router as dataset_router
from src.api.routes.deep_learning import router as deep_learning_router
from src.api.routes.evaluation import router as evaluation_router
from src.api.routes.generation import router as generation_router
from src.api.routes.health import router as health_router
from src.api.routes.prediction import router as prediction_router
from src.api.routes.preprocessing import router as preprocessing_router
from src.api.routes.scenarios import router as scenarios_router
from src.api.routes.simulation import router as simulation_router
from src.api.routes.training import router as training_router

__all__ = [
    "agent_router",
    "baselines_router",
    "cables_router",
    "dataset_router",
    "deep_learning_router",
    "evaluation_router",
    "generation_router",
    "health_router",
    "prediction_router",
    "preprocessing_router",
    "scenarios_router",
    "simulation_router",
    "training_router",
]
