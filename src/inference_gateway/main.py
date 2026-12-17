import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Response, status
from pydantic import BaseModel
from sqlalchemy import create_engine, text

from inference_gateway.access import AccessPolicy
from inference_gateway.api import install_api
from inference_gateway.config import Settings
from inference_gateway.deployments import load_deployments
from inference_gateway.registry import router as registry_router
from inference_gateway.routing import RegistryRouting
from inference_gateway.routing import router as deployment_router


class Liveness(BaseModel):
    status: Literal["alive"] = "alive"


class Readiness(BaseModel):
    status: Literal["ready", "unavailable"]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    async with AsyncExitStack() as resources:
        settings = app.state.settings
        routing = None
        app.state.cache = None
        if settings.redis_url:
            from redis.asyncio import Redis
            from redis.asyncio.retry import Retry
            from redis.backoff import NoBackoff

            from inference_gateway.cache import PredictionCache

            # Replaying a charge after a lost reply could spend the same quota twice.
            client = Redis.from_url(settings.redis_url, retry=Retry(NoBackoff(), 0))
            resources.push_async_callback(client.aclose)
            app.state.redis = client
            app.state.cache = PredictionCache(client, settings.cache_namespace)
        if url := settings.database_url:
            engine = create_engine(url, pool_pre_ping=True)
            resources.callback(engine.dispose)
            if engine.dialect.name != "postgresql" or engine.dialect.driver != "psycopg":
                raise ValueError("Use a postgresql+psycopg database URL")
            with engine.connect() as conn:
                conn.execute(
                    text("""
                        SELECT active_version, fallback_version, revision
                        FROM registry_models LIMIT 0
                    """)
                )
                conn.execute(text("SELECT model, version FROM registry_versions LIMIT 0"))
            app.state.registry_engine = engine
            routing = RegistryRouting(
                engine,
                settings.artifact_root,
                batch_window_ms=settings.batch_window_ms,
                queue_batches=settings.queue_batches,
            )

            app.state.routing = routing
        app.state.deployments, app.state.fallbacks = load_deployments(
            settings.manifest,
            resources,
            batch_window_ms=settings.batch_window_ms,
            queue_batches=settings.queue_batches,
        )
        app.state.ready = True
        try:
            yield
        finally:
            app.state.ready = False
            local = [*app.state.deployments.values(), *app.state.fallbacks.values()]
            app.state.deployments = {}
            app.state.fallbacks = {}
            app.state.registry_engine = None
            app.state.routing = None
            app.state.cache = None
            app.state.redis = None
            # Close every queue before the exit stack waits for any one calculation.
            for backend in local:
                backend.stop_accepting()
            if routing is not None:
                for backend in await asyncio.to_thread(routing.drain):
                    backend.stop_accepting()
                    resources.push_async_callback(backend.aclose)


def create_app() -> FastAPI:
    settings = Settings.from_env()
    app = FastAPI(
        title="Inference Gateway",
        version="0.1.0",
        lifespan=lifespan,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
    )
    app.state.ready = False
    app.state.settings = settings
    app.state.redis = None
    app.state.policy = None
    if settings.access_file is not None:
        if settings.allow_anonymous or not settings.redis_url:
            raise ValueError("An access file requires Redis and anonymous access disabled")
        app.state.policy = AccessPolicy.load(settings.access_file)
    app.state.registry_engine = None
    app.state.routing = None
    app.include_router(registry_router)
    app.include_router(deployment_router)
    install_api(app, settings.timeout_seconds)

    @app.get("/health/live", tags=["health"])
    async def liveness() -> Liveness:
        return Liveness()

    @app.get(
        "/health/ready",
        tags=["health"],
        responses={503: {"model": Readiness, "description": "Gateway is unavailable"}},
    )
    async def readiness(response: Response) -> Readiness:
        response.headers["Cache-Control"] = "no-store"
        if app.state.ready:
            return Readiness(status="ready")
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return Readiness(status="unavailable")

    return app
