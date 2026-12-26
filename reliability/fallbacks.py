"""Execute one selected version and at most one compatible spare."""

import asyncio
from dataclasses import dataclass
from functools import partial

from fastapi import Request

from api.middleware import APIError
from monitoring.tracing import step
from registry.model_registry import record_outcome
from reliability.circuit_breaker import CircuitOpen, ExecutionTimeout
from serving.batcher import BackendFailure
from serving.tensor import Rows, TensorBackend


@dataclass(frozen=True, slots=True)
class ModelRoute:
    """One request's selection. A registry spare is pinned by version until needed."""

    primary: TensorBackend
    fallback: TensorBackend | str | None = None
    canary_revision: int | None = None


def compatible(primary: TensorBackend, spare: TensorBackend) -> bool:
    """Allow different runtimes and batch limits, but only an identical FP32 interface."""
    left, right = primary.capabilities, spare.capabilities
    return (
        primary.spec.version != spare.spec.version
        and primary.spec.input_shape == spare.spec.input_shape
        and primary.spec.output_shape == spare.spec.output_shape
        and left.input_contract == right.input_contract
        and left.output_contract == right.output_contract
        and left.precision == right.precision == "fp32"
    )


async def infer_rows(
    request: Request,
    model: str,
    backend: TensorBackend,
    rows: Rows,
    *,
    canary_revision: int | None = None,
) -> Rows:
    state = request.app.state
    deadline = request.state.deadline
    tenant = request.state.tenant
    name = tenant.name if tenant else None

    async def compute(items: Rows) -> Rows:
        # Time only fresh work, once per candidate request, even across several chunks.
        if canary_revision is None or state.routing is None:
            return await backend.execute(items, deadline, tenant=name)
        report = partial(
            record_outcome, state.routing.engine, model, canary_revision, backend.spec.version
        )
        clock = asyncio.get_running_loop().time
        started = clock()
        try:
            result = await backend.execute(items, deadline, tenant=name)
        except (BackendFailure, ExecutionTimeout):
            state.metrics.canary["failure"] += 1
            await asyncio.to_thread(report, None)
            raise
        state.metrics.canary["success"] += 1
        await asyncio.to_thread(report, (clock() - started) * 1000)
        return result

    if state.cache is None or backend.cache_identity is None:
        return await compute(rows)
    outputs, request.state.cache_status = await state.cache.predict(
        name, model, backend, rows, deadline, compute, state.metrics
    )
    return outputs


async def infer_with_fallback(
    request: Request, model: str, route: ModelRoute, rows: Rows
) -> tuple[Rows, TensorBackend]:
    try:
        with step("primary", version=route.primary.spec.version):
            outputs = await infer_rows(
                request, model, route.primary, rows, canary_revision=route.canary_revision
            )
    except (BackendFailure, ExecutionTimeout, CircuitOpen):
        if route.fallback is None or not request.app.state.ready:
            raise
    else:
        return outputs, route.primary

    if asyncio.get_running_loop().time() >= request.state.deadline:
        raise TimeoutError
    spare = route.fallback
    if isinstance(spare, str):
        routing = request.app.state.routing
        try:
            spare = await asyncio.to_thread(routing.pinned, model, spare, in_flight=True)
        except APIError as exc:
            raise APIError(503, "fallback_unavailable", "Fallback is unavailable") from exc
        if not request.app.state.ready:
            raise APIError(503, "unavailable", "Gateway is shutting down")
    if not compatible(route.primary, spare):
        raise APIError(503, "fallback_unavailable", "Fallback is incompatible")

    # Retry the whole valid set once, using the spare's cache, batch limit and breaker.
    with step("fallback", version=spare.spec.version):
        outputs = await infer_rows(request, model, spare, rows)
    return outputs, spare
