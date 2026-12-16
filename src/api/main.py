"""FastAPI application factory and uvicorn entry point."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import (
    agent_router,
    baselines_router,
    cables_router,
    dataset_router,
    deep_learning_router,
    evaluation_router,
    generation_router,
    health_router,
    prediction_router,
    preprocessing_router,
    scenarios_router,
    simulation_router,
    training_router,
)
from src.core.config import AppSettings, get_settings
from src.core.exceptions import register_exception_handlers
from src.core.logging import get_logger, reset_request_id, set_request_id, setup_logging
from src.db.session import (
    create_session_factory,
    create_sqlite_engine,
    init_db,
    seed_default_cable_profile,
)
from src.services.job_queue import BackgroundJobManager

logger = get_logger("api.main")


def _ensure_project_directories(settings: AppSettings) -> None:
    """Ensure runtime data and log directories exist."""
    for rel_dir in (
        settings.dataset.raw_dir,
        settings.dataset.synthetic_dir,
        settings.dataset.scenarios_dir,
        settings.dataset.processed_dir,
        settings.dataset.artifacts_dir,
        settings.model.checkpoint_dir,
        settings.model.experiments_dir,
        settings.logging.log_dir,
    ):
        settings.resolve_path(rel_dir).mkdir(parents=True, exist_ok=True)


def create_app(settings: AppSettings | None = None) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        setup_logging(cfg.logging, project_root=cfg.project_root)
        _ensure_project_directories(cfg)

        engine = create_sqlite_engine(
            cfg.resolved_database_url(),
            echo=cfg.database.echo,
            pool_pre_ping=cfg.database.pool_pre_ping,
            enable_wal_mode=cfg.database.enable_wal_mode,
        )
        session_factory = create_session_factory(engine)
        job_manager = BackgroundJobManager(
            cfg.resolve_path(cfg.dataset.artifacts_dir) / "_job_queue",
            max_workers=2,
        )
        application.state.settings = cfg
        application.state.engine = engine
        application.state.session_factory = session_factory
        application.state.job_manager = job_manager

        init_db(engine)
        with session_factory() as session:
            seed_default_cable_profile(session, cfg)

        logger.info(
            "FastAPI startup complete (env=%s, db=%s).",
            cfg.project.environment,
            cfg.resolved_database_url(),
        )
        try:
            yield
        finally:
            job_manager.shutdown(wait=False)
            engine.dispose()
            logger.info("FastAPI shutdown complete; job queue and database engine disposed.")

    application = FastAPI(
        title=cfg.api.title,
        version=cfg.project.version,
        description=cfg.project.full_title,
        debug=cfg.debug,
        lifespan=lifespan,
    )
    application.state.settings = cfg

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def request_context_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        token = set_request_id(request_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            response.headers["X-Request-ID"] = request_id
            response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
            logger.info(
                "%s %s -> %s (%.2f ms)",
                request.method,
                request.url.path,
                response.status_code,
                elapsed_ms,
            )
            return response
        finally:
            reset_request_id(token)

    register_exception_handlers(application)
    application.include_router(health_router)
    application.include_router(cables_router)
    application.include_router(simulation_router)
    application.include_router(scenarios_router)
    application.include_router(agent_router)
    application.include_router(preprocessing_router)
    application.include_router(dataset_router)
    application.include_router(baselines_router)
    application.include_router(deep_learning_router)
    application.include_router(evaluation_router)
    application.include_router(generation_router)
    application.include_router(training_router)
    application.include_router(prediction_router)
    return application


app = create_app()


if __name__ == "__main__":
    active_settings = get_settings()
    uvicorn.run(
        "src.api.main:app",
        host=active_settings.api.host,
        port=active_settings.api.port,
        reload=active_settings.debug,
    )
