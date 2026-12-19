"""Gateway entry point, worker lifetime and prediction endpoints."""

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from math import prod
from os import environ
from pathlib import Path
from typing import Annotated, Literal, Self

from fastapi import APIRouter, FastAPI, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field, model_validator
from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff

from api.middleware import APIError, ErrorDetail, Failure, PredictionRoute, install_api
from api.rate_limit import AccessPolicy, admit
from api.router import RegistryRouting, deployments, load_deployments, resolve
from registry.model_registry import open_registry
from registry.model_registry import router as registry
from reliability.fallbacks import infer_with_fallback
from serving.cache import PredictionCache
from serving.tensor import MAX_ITEMS, MAX_VALUES, BackendKind, Identifier, Rows


class Settings(BaseModel):
    model_config = ConfigDict(alias_generator=lambda name: "GATEWAY_" + name.upper())

    database_url: str | None = Field(default=None, repr=False)
    artifact_root: Path = Path("artifacts")
    docs_enabled: bool = True
    model_manifest: Path | None = None
    batch_window_ms: float = Field(default=0, ge=0, allow_inf_nan=False)
    queue_batches: int | None = Field(default=None, gt=0)
    timeout_seconds: float = Field(default=30, gt=0, allow_inf_nan=False)
    redis_url: str | None = Field(default=None, repr=False)
    access_file: Path | None = None
    allow_anonymous: bool = False
    limit_namespace: str = Field(default="default", min_length=1)
    cache_namespace: str = Field(default="default", min_length=1)


class Liveness(BaseModel):
    status: Literal["alive"] = "alive"


class Readiness(BaseModel):
    status: Literal["ready", "unavailable"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    state = app.state
    routing = None
    settings = state.settings
    options = dict(batch_window_ms=settings.batch_window_ms, queue_batches=settings.queue_batches)
    async with AsyncExitStack() as resources:
        if settings.redis_url:
            # A retried charge could spend the same quota twice.
            state.redis = Redis.from_url(settings.redis_url, retry=Retry(NoBackoff(), 0))
            resources.push_async_callback(state.redis.aclose)
            state.cache = PredictionCache(state.redis, settings.cache_namespace)
        if settings.database_url:
            engine = open_registry(settings.database_url, resources)
            routing = RegistryRouting(engine, settings.artifact_root, options)
        state.deployments = load_deployments(settings.model_manifest, resources, **options)
        state.routing = routing
        state.ready = True
        try:
            yield
        finally:
            state.ready = False
            routes, state.deployments = state.deployments, {}
            state.routing = None
            state.cache = state.redis = None
            # Stop all queues before waiting for the first worker to finish.
            for route in routes.values():
                route.primary.stop_accepting()
                if route.fallback:
                    route.fallback.stop_accepting()
            if routing:
                for backend in await asyncio.to_thread(routing.drain):
                    backend.stop_accepting()
                    resources.push_async_callback(backend.aclose)


Number = Annotated[float, Field(strict=True, ge=-3.4028234663852886e38, le=3.4028234663852886e38)]
Sample = Annotated[list[Number], Field(min_length=1, max_length=MAX_VALUES)]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Identifier | None = None
    input: Sample


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Identifier | None = None
    inputs: Annotated[list[Sample], Field(min_length=1, max_length=MAX_ITEMS)]

    @model_validator(mode="after")
    def check_total_size(self) -> Self:
        if sum(map(len, self.inputs)) > MAX_VALUES:
            raise ValueError("Batch exceeds the element limit")
        return self


class Execution(BaseModel):
    model: str
    version: str
    backend: BackendKind
    runtime: str
    device: str
    precision: str
    fallback_used: bool


class Result(BaseModel):
    output: list[float]
    execution: Execution


class Prediction(Result):
    request_id: str


class ItemError(BaseModel):
    error: ErrorDetail


class BatchResponse(BaseModel):
    request_id: str
    results: list[Result | ItemError]


router = APIRouter(
    route_class=PredictionRoute,
    prefix="/v1/models",
    tags=["inference"],
    responses={s: {"model": Failure} for s in (401, 403, 404, 409, 422, 429, 500, 502, 503, 504)},
)


async def run_prediction(
    request: Request, model: str, version: str | None, rows: Rows
) -> list[Result | ItemError]:
    await admit(request, len(rows))
    route = await resolve(request, model, version)
    width = prod(route.primary.spec.input_shape)
    slots = [i for i, row in enumerate(rows) if len(row) == width]
    if len(slots) * prod(route.primary.spec.output_shape) > MAX_VALUES:
        raise APIError(422, "batch_too_large", "Batch output exceeds the element limit")
    error = ErrorDetail(code="invalid_shape", message=f"Expected {width} values per sample")
    results: list[Result | ItemError] = [ItemError(error=error)] * len(rows)
    if not slots:
        return results
    valid = rows if len(rows) == len(slots) else [rows[i] for i in slots]
    outputs, producer = await infer_with_fallback(request, model, route, valid)
    caps = producer.capabilities
    execution = Execution(
        model=model,
        version=producer.spec.version,
        backend=caps.backend,
        runtime=caps.runtime,
        device=caps.device,
        precision=caps.precision,
        fallback_used=producer is not route.primary,
    )
    for i, output in zip(slots, outputs, strict=True):
        results[i] = Result(output=output, execution=execution)
    return results


@router.post("/{model}/predict")
async def predict(model: Identifier, body: PredictionRequest, request: Request) -> Prediction:
    [result] = await run_prediction(request, model, body.version, [body.input])
    if isinstance(result, ItemError):
        raise APIError(422, result.error.code, result.error.message)
    return Prediction(
        request_id=request.state.request_id, output=result.output, execution=result.execution
    )


@router.post("/{model}/predict-batch")
async def predict_batch(model: Identifier, body: BatchRequest, request: Request) -> BatchResponse:
    results = await run_prediction(request, model, body.version, body.inputs)
    return BatchResponse(request_id=request.state.request_id, results=results)


def create_app() -> FastAPI:
    settings = Settings.model_validate(environ)
    app = FastAPI(
        title="Inference Gateway",
        version="0.1.0",
        lifespan=lifespan,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
    )
    app.state.ready = False
    app.state.settings = settings
    app.state.redis = app.state.cache = None
    app.state.policy = None
    if settings.access_file is not None:
        if settings.allow_anonymous or not settings.redis_url:
            raise ValueError("An access file requires Redis and anonymous access disabled")
        app.state.policy = AccessPolicy.load(settings.access_file)
    app.state.routing = None
    app.include_router(registry)
    app.include_router(deployments)
    app.include_router(router)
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
