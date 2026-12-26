"""Gateway entry point, worker lifetime and prediction endpoints."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from math import prod
from os import environ
from pathlib import Path
from typing import Annotated, Literal, Self

from fastapi import APIRouter, FastAPI, Request, Response, status
from httpx import AsyncClient
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, model_validator
from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import RedisError

from api.middleware import APIError, ErrorDetail, Failure, PredictionRoute, authorize, install_api
from api.rate_limit import AccessPolicy, admit
from api.router import RegistryRouting, deployments, load_deployments, resolve
from monitoring.metrics import Metrics
from monitoring.tracing import step
from registry.model_registry import open_registry
from registry.model_registry import router as registry
from reliability.fallbacks import infer_with_fallback
from serving.cache import PredictionCache
from serving.llm_backend import ChatRequest, Completion, LLMBackend
from serving.tensor import MAX_ITEMS, MAX_VALUES, BackendKind, Identifier, Rows


class Settings(BaseModel):
    model_config = ConfigDict(alias_generator=lambda name: "GATEWAY_" + name.upper())

    database_url: str | None = Field(default=None, repr=False)
    artifact_root: Path = Path("artifacts")
    docs_enabled: bool = True
    model_manifest: Path | None = None
    llm_model: str | None = Field(default=None, pattern=r"^\S+$", max_length=256)
    llm_name: Identifier = "local-chat"
    llm_base_url: AnyHttpUrl = AnyHttpUrl("http://127.0.0.1:11434/v1")
    llm_timeout_seconds: float = Field(default=25, gt=0, allow_inf_nan=False)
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
    redis = cache = routing = lookups = llm = None
    settings = state.settings
    options = dict(
        batch_window_ms=settings.batch_window_ms,
        queue_batches=settings.queue_batches,
        metrics=state.metrics,
    )
    async with AsyncExitStack() as resources:
        if settings.redis_url:
            # A retried charge could spend the same quota twice.
            redis = Redis.from_url(settings.redis_url, retry=Retry(NoBackoff(), 0))
            resources.push_async_callback(redis.aclose)
            cache = PredictionCache(redis, settings.cache_namespace)
            # Protected requests already open the connection during the quota check.
            if settings.allow_anonymous:
                with suppress(RedisError, OSError):
                    async with asyncio.timeout(0.5):
                        await redis.ping()
        if settings.database_url:
            engine = open_registry(settings.database_url, resources)
            # Match the five persistent DB connections. Keep model threads free during bursts.
            lookups = ThreadPoolExecutor(max_workers=5, thread_name_prefix="registry")
            resources.push_async_callback(asyncio.to_thread, lookups.shutdown, cancel_futures=True)
            routing = RegistryRouting(engine, settings.artifact_root, options)
        routes = load_deployments(settings.model_manifest, resources, **options)
        if settings.llm_model:
            client = await resources.enter_async_context(
                AsyncClient(base_url=str(settings.llm_base_url), timeout=None, trust_env=False)
            )
            llm = LLMBackend(
                client, settings.llm_model, settings.llm_timeout_seconds, state.metrics
            )
        # Publish only after every configured resource has started successfully.
        state.redis, state.cache = redis, cache
        state.routing, state.lookups = routing, lookups
        state.deployments, state.llm = routes, llm
        state.ready = True
        try:
            yield
        finally:
            state.ready = False
            state.deployments = {}
            state.llm = state.routing = state.lookups = state.cache = state.redis = None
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


class PredictionRequest(BaseModel, extra="forbid"):
    version: Identifier | None = None
    input: Sample


class BatchRequest(BaseModel, extra="forbid"):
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
    with step("admit", rows=len(rows)):
        await admit(request, len(rows))
    with step("select") as selection:
        route = await resolve(request, model, version)
        selection.update(
            model=model,
            version=route.primary.spec.version,
            canary=route.canary_revision is not None,
        )
    width = prod(route.primary.spec.input_shape)
    slots = [i for i, row in enumerate(rows) if len(row) == width]
    if len(slots) * prod(route.primary.spec.output_shape) > MAX_VALUES:
        raise APIError(422, "batch_too_large", "Batch output exceeds the element limit")
    results: list[Result | ItemError] = []
    if len(slots) != len(rows):
        error = ErrorDetail(code="invalid_shape", message=f"Expected {width} values per sample")
        results = [ItemError(error=error)] * len(rows)
        if not slots:
            return results
    valid = [rows[i] for i in slots] if results else rows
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
    if execution.fallback_used:
        request.app.state.metrics.fallbacks += 1
    pairs = zip(slots, outputs, strict=True)
    if not results:
        return [Result(output=out, execution=execution) for _, out in pairs]
    for i, output in pairs:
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


class ChatResponse(Completion):
    request_id: str
    model: str
    backend: Literal[BackendKind.LOCAL_LLM] = BackendKind.LOCAL_LLM


@router.post("/{model}/chat")
async def chat(model: Identifier, body: ChatRequest, request: Request) -> ChatResponse:
    state = request.app.state
    with step("admit", rows=1):
        await admit(request, 1)
    with step("select") as selection:
        if not state.ready:
            raise APIError(503, "unavailable", "Gateway is unavailable")
        if state.llm is None or model != state.settings.llm_name:
            raise APIError(404, "model_not_found", "Unknown chat model")
        selection["model"] = model
    result = await state.llm.complete(body)
    return ChatResponse(request_id=request.state.request_id, model=model, **result.model_dump())


def create_app() -> FastAPI:
    settings = Settings.model_validate(environ)
    app = FastAPI(
        title="Inference Gateway",
        version="1.0.0",
        lifespan=lifespan,
        # Own the server span and keep validation inputs and exception text out of telemetry.
        telemetry={"tracing": False, "logs": False},
        openapi_url="/openapi.json" if settings.docs_enabled else None,
    )
    app.state.ready = False
    app.state.deployments = {}
    app.state.settings = settings
    app.state.metrics = Metrics()
    app.state.llm = app.state.routing = app.state.redis = app.state.cache = None
    app.state.policy = None
    if settings.access_file is not None:
        if settings.allow_anonymous or not settings.redis_url:
            raise ValueError("An access file requires Redis and anonymous access disabled")
        app.state.policy = AccessPolicy.load(settings.access_file)
    app.include_router(registry)
    app.include_router(deployments)
    app.include_router(router)
    install_api(app, settings.timeout_seconds)

    @app.get("/metrics", include_in_schema=False)
    async def metrics(request: Request) -> Response:
        authorize(request, admin=True)
        return Response(
            app.state.metrics.render(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
            headers={"Cache-Control": "no-store"},
        )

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
