import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Response, status
from pydantic import BaseModel
from sqlalchemy import create_engine, text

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
        if url := app.state.settings.database_url:
            engine = create_engine(url, pool_pre_ping=True)
            resources.callback(engine.dispose)
            if engine.dialect.name != "postgresql" or engine.dialect.driver != "psycopg":
                raise ValueError("Use a postgresql+psycopg database URL")
            with engine.connect() as conn:
                conn.execute(text("SELECT active_version, revision FROM registry_models LIMIT 0"))
                conn.execute(text("SELECT model, version FROM registry_versions LIMIT 0"))
            app.state.registry_engine = engine
            routing = RegistryRouting(engine, app.state.settings.artifact_root)

            async def close_registry() -> None:
                for backend in await asyncio.to_thread(routing.drain):
                    await backend.aclose()

            resources.push_async_callback(close_registry)
            app.state.routing = routing
        app.state.deployments = load_deployments(app.state.settings.manifest, resources)
        app.state.ready = True
        try:
            yield
        finally:
            app.state.ready = False
            app.state.deployments = {}
            app.state.registry_engine = None
            app.state.routing = None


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
