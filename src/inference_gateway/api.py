"""HTTP contract for version-pinned single and explicit batch predictions."""

import asyncio
from math import prod
from typing import TYPE_CHECKING, Annotated, Literal, Self
from uuid import uuid4

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.exc import OperationalError
from starlette.exceptions import HTTPException

from inference_gateway.deployments import MAX_ITEMS, MAX_VALUES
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
    fallback_used: Literal[False] = False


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
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code


async def resolve(request: Request, model: str, version: str | None) -> "TensorBackend":
    if not request.app.state.ready:
        raise APIError(503, "unavailable", "Gateway is unavailable")
    routing = request.app.state.routing
    if routing is not None:
        async with asyncio.timeout_at(request.state.deadline):
            registered = await asyncio.to_thread(routing.find, model, version)
        if registered is not None:
            return registered
    backend = request.app.state.deployments.get(model)
    if backend is None:
        raise APIError(404, "model_not_found", "Unknown model")
    if version is not None and version != backend.spec.version:
        raise APIError(404, "version_not_found", "Unknown model version")
    return backend


def identity(model: str, backend: "TensorBackend") -> Execution:
    caps = backend.capabilities
    return Execution(
        model=model,
        version=backend.spec.version,
        backend=caps.backend,
        runtime=caps.runtime,
        device=caps.device,
        precision=caps.precision,
    )


def shape_error(width: int) -> ErrorDetail:
    return ErrorDetail(code="invalid_shape", message=f"Expected {width} values per sample")


router = APIRouter(
    prefix="/v1/models",
    tags=["inference"],
    responses={s: {"model": Failure} for s in (404, 409, 422, 500, 502, 503, 504)},
)


@router.post("/{model}/predict")
async def predict(model: Identifier, body: PredictionRequest, request: Request) -> Prediction:
    backend = await resolve(request, model, body.version)
    width = prod(backend.spec.input_shape)
    if len(body.input) != width:
        error = shape_error(width)
        raise APIError(422, error.code, error.message)
    output = await backend.infer(body.input, deadline=request.state.deadline)
    return Prediction(
        request_id=request.state.request_id, output=output, execution=identity(model, backend)
    )


@router.post("/{model}/predict-batch")
async def predict_batch(model: Identifier, body: BatchRequest, request: Request) -> BatchResponse:
    backend = await resolve(request, model, body.version)
    width = prod(backend.spec.input_shape)
    slots = [i for i, item in enumerate(body.inputs) if len(item) == width]
    if len(slots) * prod(backend.spec.output_shape) > MAX_VALUES:
        raise APIError(422, "batch_too_large", "Batch output exceeds the element limit")
    results: list[Result | ItemError] = [ItemError(error=shape_error(width))] * len(body.inputs)
    execution = identity(model, backend)
    size = backend.spec.max_batch_size
    for start in range(0, len(slots), size):
        positions = slots[start : start + size]
        items = [body.inputs[i] for i in positions]
        outputs = await backend.infer_batch(items, deadline=request.state.deadline)
        for i, output in zip(positions, outputs, strict=True):
            results[i] = Result(output=output, execution=execution)
    return BatchResponse(request_id=request.state.request_id, results=results)


def install_api(app: FastAPI, timeout_seconds: float) -> None:
    @app.middleware("http")
    async def identify(request: Request, call_next):
        request.state.request_id = str(uuid4())
        request.state.deadline = asyncio.get_running_loop().time() + timeout_seconds
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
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
        return failure(request, exc.status, exc.code, str(exc))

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
        return failure(request, 504, "deadline_exceeded", "Inference deadline expired")

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        response = failure(request, exc.status_code, "http_error", str(exc.detail))
        response.headers.update(exc.headers or {})
        return response

    app.include_router(router)
