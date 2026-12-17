"""HTTP contract for version-pinned single and explicit batch predictions."""

import asyncio
import hashlib
from hmac import compare_digest
from math import prod
from typing import TYPE_CHECKING, Annotated, Self
from uuid import uuid4

from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, model_validator
from redis.exceptions import RedisError
from sqlalchemy.exc import OperationalError
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect

from inference_gateway.access import AccessPolicy, Tenant, charge
from inference_gateway.circuit import CircuitOpen, ExecutionTimeout
from inference_gateway.deployments import MAX_ITEMS, MAX_VALUES, ModelRoute, compatible
from inference_gateway.serving import BackendBusy, BackendFailure, BackendKind, Identifier

if TYPE_CHECKING:
    from inference_gateway.tensor import TensorBackend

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


class ErrorDetail(BaseModel):
    code: str
    message: str


class Failure(ErrorDetail):
    request_id: str


class ItemError(BaseModel):
    error: ErrorDetail


class BatchResponse(BaseModel):
    request_id: str
    results: list[Result | ItemError]


class APIError(Exception):
    def __init__(self, status: int, code: str, message: str, headers: dict[str, str] | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.headers = headers or {}


def authorize(request: Request, *, admin: bool) -> Tenant | None:
    if request.app.state.settings.allow_anonymous:
        return None
    policy: AccessPolicy | None = request.app.state.policy
    if policy is None:
        raise APIError(503, "access_unconfigured", "Model access is not configured")
    values = request.headers.getlist("authorization")
    scheme, _, token = values[0].partition(" ") if len(values) == 1 else ("", "", "")
    if (
        scheme.lower() == "bearer"
        and token
        and token.isascii()
        and token.isprintable()
        and " " not in token
    ):
        digest = hashlib.sha256(token.encode()).hexdigest()
        if policy.admin_sha256 and compare_digest(digest, policy.admin_sha256):
            if admin:
                return None
            raise APIError(403, "forbidden", "Access denied")
        for tenant in policy.tenants:
            if compare_digest(digest, tenant.key_sha256):
                if admin or request.path_params["model"] not in tenant.models:
                    raise APIError(403, "forbidden", "Access denied")
                return tenant
    raise APIError(
        401, "unauthorized", "A valid API key is required", {"WWW-Authenticate": "Bearer"}
    )


class AdminRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def run(request: Request) -> Response:
            authorize(request, admin=True)
            return await handle(request)

        return run


async def admit(request: Request, count: int) -> None:
    tenant = request.state.tenant
    if tenant is None:
        return
    if count > tenant.rows_per_day:
        raise APIError(429, "quota_exceeded", "Batch exceeds the daily row quota")
    state = request.app.state
    try:
        if state.redis is None:
            raise RedisError
        reason, ms = await charge(state.redis, state.settings.limit_namespace, tenant, count)
    except (RedisError, TimeoutError, OSError) as exc:
        raise APIError(503, "limits_unavailable", "Cannot verify usage limits") from exc
    if reason:
        code = "rate_limited" if reason == 1 else "quota_exceeded"
        retry = str(max(1, (ms + 999) // 1000))
        raise APIError(429, code, "Tenant limit reached", {"Retry-After": retry})


async def resolve(request: Request, model: str, version: str | None) -> ModelRoute:
    if not request.app.state.ready:
        raise APIError(503, "unavailable", "Gateway is unavailable")
    routing = request.app.state.routing
    if routing is not None:
        registered = await asyncio.to_thread(routing.find, model, version)
        if not request.app.state.ready:
            raise APIError(503, "unavailable", "Gateway is shutting down")
        if registered is not None:
            return registered
    backend = request.app.state.deployments.get(model)
    if backend is None:
        raise APIError(404, "model_not_found", "Unknown model")
    spare = request.app.state.fallbacks.get(model)
    if version is None:
        return ModelRoute(backend, spare)
    if spare is not None and version == spare.spec.version:
        return ModelRoute(spare)
    if version != backend.spec.version:
        raise APIError(404, "version_not_found", "Unknown model version")
    return ModelRoute(backend)


def identity(model: str, backend: "TensorBackend", *, fallback_used: bool) -> Execution:
    caps = backend.capabilities
    return Execution(
        model=model,
        version=backend.spec.version,
        backend=caps.backend,
        runtime=caps.runtime,
        device=caps.device,
        precision=caps.precision,
        fallback_used=fallback_used,
    )


def shape_error(width: int) -> ErrorDetail:
    return ErrorDetail(code="invalid_shape", message=f"Expected {width} values per sample")


class PredictionRoute(APIRoute):
    """Apply one deadline and observe disconnects only on prediction routes."""

    def get_route_handler(self):
        handle = super().get_route_handler()

        async def run(request: Request) -> Response:
            deadline = request.state.deadline
            async with asyncio.timeout_at(deadline):
                request.state.tenant = authorize(request, admin=False)
                # FastAPI reuses this body. Only then is receive free to watch for disconnects.
                try:
                    await request.body()
                except ClientDisconnect:
                    return Response(status_code=499)
                prediction = asyncio.create_task(handle(request))
                disconnect = asyncio.create_task(request.receive())
                try:
                    await asyncio.wait(
                        (prediction, disconnect), return_when=asyncio.FIRST_COMPLETED
                    )
                    if disconnect.done() and disconnect.result()["type"] == "http.disconnect":
                        return Response(status_code=499)
                    response = await prediction
                    if asyncio.get_running_loop().time() >= deadline:
                        raise TimeoutError
                    return response
                finally:
                    disconnect.cancel()
                    prediction.cancel()
                    await asyncio.gather(disconnect, prediction, return_exceptions=True)

        return run


router = APIRouter(
    route_class=PredictionRoute,
    prefix="/v1/models",
    tags=["inference"],
    responses={s: {"model": Failure} for s in (401, 403, 404, 409, 422, 429, 500, 502, 503, 504)},
)


async def infer_rows(
    request: Request, model: str, backend: "TensorBackend", rows: list[Sample]
) -> list[list[float]]:
    deadline = request.state.deadline

    async def compute(items: list[Sample]) -> list[list[float]]:
        if len(items) == 1:
            return [await backend.infer(items[0], deadline=deadline)]
        size = backend.spec.max_batch_size
        outputs = []
        for start in range(0, len(items), size):
            outputs.extend(
                await backend.infer_batch(items[start : start + size], deadline=deadline)
            )
        return outputs

    cache = request.app.state.cache
    if cache is None or backend.cache_identity is None or not rows:
        return await compute(rows)
    tenant = request.state.tenant
    outputs, request.state.cache_status = await cache.predict(
        tenant.name if tenant else None, model, backend, rows, deadline, compute
    )
    return outputs


async def infer_with_fallback(
    request: Request, model: str, route: ModelRoute, rows: list[Sample]
) -> tuple[list[list[float]], Execution]:
    try:
        outputs = await infer_rows(request, model, route.primary, rows)
    except (BackendFailure, ExecutionTimeout, CircuitOpen):
        if route.fallback is None or not request.app.state.ready:
            raise
    else:
        return outputs, identity(model, route.primary, fallback_used=False)

    if asyncio.get_running_loop().time() >= request.state.deadline:
        raise TimeoutError
    spare = route.fallback
    if isinstance(spare, str):
        routing = request.app.state.routing
        try:
            spare = await asyncio.to_thread(routing.pinned, model, spare)
        except APIError as exc:
            raise APIError(503, "fallback_unavailable", "Fallback is unavailable") from exc
        if not request.app.state.ready:
            raise APIError(503, "unavailable", "Gateway is shutting down")
    if not compatible(route.primary, spare):
        raise APIError(503, "fallback_unavailable", "Fallback is incompatible")

    # Retry the whole valid set once, using the spare's cache, batch limit and breaker.
    outputs = await infer_rows(request, model, spare, rows)
    return outputs, identity(model, spare, fallback_used=True)


@router.post("/{model}/predict")
async def predict(model: Identifier, body: PredictionRequest, request: Request) -> Prediction:
    await admit(request, 1)
    route = await resolve(request, model, body.version)
    width = prod(route.primary.spec.input_shape)
    if len(body.input) != width:
        error = shape_error(width)
        raise APIError(422, error.code, error.message)
    [output], execution = await infer_with_fallback(request, model, route, [body.input])
    return Prediction(request_id=request.state.request_id, output=output, execution=execution)


@router.post("/{model}/predict-batch")
async def predict_batch(model: Identifier, body: BatchRequest, request: Request) -> BatchResponse:
    await admit(request, len(body.inputs))
    route = await resolve(request, model, body.version)
    width = prod(route.primary.spec.input_shape)
    slots = [i for i, item in enumerate(body.inputs) if len(item) == width]
    if len(slots) * prod(route.primary.spec.output_shape) > MAX_VALUES:
        raise APIError(422, "batch_too_large", "Batch output exceeds the element limit")
    results: list[Result | ItemError] = [ItemError(error=shape_error(width))] * len(body.inputs)
    outputs, execution = await infer_with_fallback(
        request, model, route, [body.inputs[i] for i in slots]
    )
    for i, output in zip(slots, outputs, strict=True):
        results[i] = Result(output=output, execution=execution)
    return BatchResponse(request_id=request.state.request_id, results=results)


def install_api(app: FastAPI, timeout_seconds: float) -> None:
    @app.middleware("http")
    async def identify(request: Request, call_next):
        request.state.request_id = str(uuid4())
        request.state.deadline = asyncio.get_running_loop().time() + timeout_seconds
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        if response.status_code == 200 and hasattr(request.state, "cache_status"):
            response.headers["X-Cache"] = request.state.cache_status
        return response

    def failure(request: Request, status: int, code: str, message: str) -> JSONResponse:
        body = Failure(request_id=request.state.request_id, code=code, message=message)
        return JSONResponse(
            body.model_dump(), status_code=status, headers={"X-Request-ID": body.request_id}
        )

    @app.exception_handler(Exception)
    async def internal_error(request: Request, exc: Exception):
        return failure(request, 500, "internal_error", "Internal server error")

    @app.exception_handler(OperationalError)
    async def database_error(request: Request, exc: OperationalError):
        return failure(request, 503, "registry_unavailable", "Model registry is unavailable")

    @app.exception_handler(APIError)
    async def api_error(request: Request, exc: APIError):
        response = failure(request, exc.status, exc.code, str(exc))
        response.headers.update(exc.headers)
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        return failure(request, 422, "invalid_request", "Request does not match the API schema")

    @app.exception_handler(BackendBusy)
    async def unavailable(request: Request, exc: BackendBusy):
        return failure(request, 503, "backend_busy", "Deployment is at capacity")

    @app.exception_handler(BackendFailure)
    async def execution_failed(request: Request, exc: BackendFailure):
        return failure(request, 502, "backend_failure", "Model execution failed")

    @app.exception_handler(TimeoutError)
    async def timed_out(request: Request, exc: TimeoutError):
        if isinstance(exc, ExecutionTimeout):
            return failure(request, 504, "execution_timeout", "Model execution timed out")
        return failure(request, 504, "deadline_exceeded", "Inference deadline expired")

    @app.exception_handler(CircuitOpen)
    async def circuit_open(request: Request, exc: CircuitOpen):
        response = failure(request, 503, "circuit_open", "Model temporarily unavailable")
        response.headers["Retry-After"] = str(exc.retry_after)
        return response

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        response = failure(request, exc.status_code, "http_error", str(exc.detail))
        response.headers.update(exc.headers or {})
        return response

    app.include_router(router)
