"""HTTP identity, access checks, cancellation and safe errors."""

import asyncio
import hashlib
from hmac import compare_digest
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel
from sqlalchemy.exc import OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeout
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from monitoring.tracing import request_trace
from reliability.circuit_breaker import CircuitOpen, ExecutionTimeout
from serving.batcher import BackendBusy, BackendFailure


class ErrorDetail(BaseModel):
    code: str
    message: str


class Failure(ErrorDetail):
    request_id: str


class APIError(HTTPException):
    def __init__(self, status: int, code: str, message: str, headers: dict[str, str] | None = None):
        super().__init__(status, message, headers)
        self.code = code


def authorize(request: Request, *, admin: bool):
    if request.app.state.settings.allow_anonymous:
        return None
    policy = request.app.state.policy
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


class PredictionRoute(APIRoute):
    """Apply one deadline and observe disconnects only on prediction routes."""

    def get_route_handler(self):
        handle = super().get_route_handler()

        async def run(request: Request) -> Response:
            request.state.operation = self.name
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


# Register concrete exception types so unrelated programming errors still propagate to logs.
REGISTRY_UNAVAILABLE = (503, "registry_unavailable", "Model registry is unavailable")
ERRORS = {
    OperationalError: REGISTRY_UNAVAILABLE,
    PoolTimeout: REGISTRY_UNAVAILABLE,
    RequestValidationError: (422, "invalid_request", "Request does not match the API schema"),
    BackendBusy: (503, "backend_busy", "Deployment is at capacity"),
    BackendFailure: (502, "backend_failure", "Model execution failed"),
    ExecutionTimeout: (504, "execution_timeout", "Model execution timed out"),
    TimeoutError: (504, "deadline_exceeded", "Inference deadline expired"),
    CircuitOpen: (503, "circuit_open", "Model temporarily unavailable"),
    Exception: (500, "internal_error", "Internal server error"),
}


async def failure(request: Request, exc: Exception) -> JSONResponse:
    headers = {"X-Request-ID": request.state.request_id, "X-Trace-ID": request.state.trace_id}
    if isinstance(exc, HTTPException):
        status, message = exc.status_code, str(exc.detail)
        code = exc.code if isinstance(exc, APIError) else "http_error"
        headers.update(exc.headers or {})
    else:
        status, code, message = next(ERRORS[t] for t in type(exc).__mro__ if t in ERRORS)
        if isinstance(exc, CircuitOpen):
            headers["Retry-After"] = str(exc.retry_after)
    request.state.error_code = code
    body = Failure(request_id=request.state.request_id, code=code, message=message)
    return JSONResponse(body.model_dump(), status_code=status, headers=headers)


def identify(inner: ASGIApp, timeout_seconds: float) -> ASGIApp:
    """Observe the response start directly, without a second stream for the body."""

    async def handle(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await inner(scope, receive, send)
        request = Request(scope)
        state = request.state
        state.request_id = str(uuid4())
        clock = asyncio.get_running_loop().time
        started = clock()
        state.deadline = started + timeout_seconds
        elapsed = None

        async def respond(message: Message) -> None:
            nonlocal elapsed
            if message["type"] == "http.response.start":
                elapsed = clock() - started
                entry["status"] = message["status"]
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = state.request_id
                headers["X-Trace-ID"] = state.trace_id
                headers["Server-Timing"] = f"gateway;dur={elapsed * 1000:.3f}"
                if message["status"] == 200 and hasattr(state, "cache_status"):
                    headers["X-Cache"] = state.cache_status
            await send(message)

        with request_trace(request) as entry:
            try:
                await inner(scope, receive, respond)
            except asyncio.CancelledError:
                entry["status"] = 499
                raise
            finally:
                if operation := getattr(state, "operation", None):
                    metrics = request.app.state.metrics
                    metrics.requests[operation, entry["status"]] += 1
                    metrics.request_time.observe(
                        elapsed if elapsed is not None else clock() - started
                    )

    return handle


def install_api(app: FastAPI, timeout_seconds: float) -> None:
    app.add_middleware(identify, timeout_seconds=timeout_seconds)
    for error in (*ERRORS, HTTPException):
        app.add_exception_handler(error, failure)
