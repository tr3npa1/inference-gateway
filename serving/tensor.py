"""Shared FP32 contract, warmup and execution for both runtimes."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Callable, Sequence
from enum import StrEnum
from math import prod
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import BaseModel, Field, model_validator

from monitoring.metrics import Metrics
from monitoring.tracing import step
from reliability.circuit_breaker import CircuitBreaker, CircuitOpen, ExecutionTimeout
from serving.batcher import BackendBusy, BackendFailure, DynamicBatcher

if TYPE_CHECKING:
    import numpy as np

type Runner = Callable[[np.ndarray], np.ndarray]
type Rows = list[list[float]]

Identifier = Annotated[str, Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9._:-]*$")]
Capacity = Annotated[int, Field(gt=0, strict=True)]


class BackendKind(StrEnum):
    ONNX = "onnx"
    PYTORCH = "pytorch"
    LOCAL_LLM = "local-llm"


Shape = Annotated[tuple[Capacity, ...], Field(min_length=1, max_length=8)]
MAX_ITEMS = 64
MAX_VALUES = 4_194_304


class Deployment(BaseModel, extra="forbid", frozen=True):
    version: Identifier
    backend: Literal[BackendKind.ONNX, BackendKind.PYTORCH]
    artifact: Path
    device: Literal["cpu", "cuda:0"] = "cpu"
    input_contract: Identifier
    output_contract: Identifier
    input_shape: Shape
    output_shape: Shape
    max_batch_size: Annotated[Capacity, Field(le=MAX_ITEMS)] = 1
    cache_ttl_seconds: int = Field(default=0, strict=True, ge=0, le=2_147_483_647)
    failure_threshold: Capacity = 3
    cooldown_seconds: float = Field(default=30, strict=True, gt=0, allow_inf_nan=False)
    execution_timeout_seconds: float = Field(default=30, strict=True, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_size(self) -> Self:
        if max(prod(self.input_shape), prod(self.output_shape)) * self.max_batch_size > MAX_VALUES:
            raise ValueError("Configured tensor batch exceeds the element limit")
        return self


class BackendCapabilities(BaseModel, extra="forbid", frozen=True):
    """Limits of this loaded artifact and runtime configuration."""

    backend: BackendKind
    runtime: Identifier
    device: Identifier
    precision: Identifier
    input_contract: Identifier
    output_contract: Identifier
    max_concurrent_executions: Capacity
    # None for non-tensor APIs, 1 for fixed batch-one models, N for dynamic sizes 1..N.
    max_tensor_batch_size: Capacity | None

    @model_validator(mode="after")
    def validate_tensor_limit(self) -> Self:
        if self.backend == BackendKind.LOCAL_LLM and self.max_tensor_batch_size is not None:
            raise ValueError("The chat adapter accepts individual conversations")
        if self.max_tensor_batch_size is None and self.backend != BackendKind.LOCAL_LLM:
            raise ValueError("A tensor adapter requires a tensor batch size limit")
        return self

    @property
    def supports_dynamic_batching(self) -> bool:
        return (self.max_tensor_batch_size or 0) > 1


class TensorBackend:
    def __init__(
        self,
        spec: Deployment,
        run: Runner,
        *,
        batch_window_ms: float = 0,
        queue_batches: int | None = None,
        metrics: Metrics | None = None,
    ):
        self.spec = spec
        self._metrics = metrics
        self.cache_identity: str | None = None
        self._run: Runner | None = run
        self._closing = False
        self._pending: asyncio.Future[Rows] | None = None
        self._breaker = CircuitBreaker(spec.failure_threshold, spec.cooldown_seconds)
        self._batcher = None
        if queue_batches is not None or (batch_window_ms > 0 and spec.max_batch_size > 1):
            self._batcher = DynamicBatcher(
                self._run_batch,
                spec.max_batch_size,
                batch_window_ms,
                queue_batches=queue_batches,
            )
        runtime = "torch" if spec.backend == BackendKind.PYTORCH else "ort"
        self.capabilities = BackendCapabilities(
            backend=spec.backend,
            runtime=f"{runtime}-{spec.device.split(':')[0]}",
            device=spec.device,
            precision="fp32",
            input_contract=spec.input_contract,
            output_contract=spec.output_contract,
            max_concurrent_executions=1,
            max_tensor_batch_size=spec.max_batch_size,
        )

    @classmethod
    def load(cls, spec: Deployment, artifact: Path, **options) -> Self:
        import numpy as np

        if spec.backend == BackendKind.ONNX:
            from serving.onnx_backend import onnx_runner as factory
        else:
            from serving.torch_backend import torch_runner as factory
        backend = cls(spec, factory(spec, artifact), **options)
        for size in sorted({1, spec.max_batch_size}):
            backend._execute(np.zeros((size, *spec.input_shape), dtype=np.float32))
        if spec.cache_ttl_seconds:
            # The registry already verified the digest. Local manifests only supply a path.
            excluded = {
                "artifact",
                "failure_threshold",
                "cooldown_seconds",
                "execution_timeout_seconds",
            }
            config = spec.model_dump(mode="json", exclude=excluded)
            if "sha256" not in config:
                with artifact.open("rb") as stream:
                    config["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            config["runtime"] = backend.capabilities.model_dump(mode="json")
            backend.cache_identity = hashlib.sha256(
                json.dumps(config, sort_keys=True).encode()
            ).hexdigest()
        return backend

    def _execute(self, batch: np.ndarray) -> np.ndarray:
        import numpy as np

        if self._run is None:
            raise BackendBusy
        output = self._run(batch)
        if output.shape != (len(batch), *self.spec.output_shape) or output.dtype != np.float32:
            raise ValueError("Output shape or dtype conflicts with deployment")
        if not np.isfinite(output).all():
            raise ValueError("Model produced non-finite values")
        return output

    def _predict(self, items: Sequence[list[float]]) -> Rows:
        import numpy as np

        batch = np.asarray(items, dtype=np.float32).reshape(len(items), *self.spec.input_shape)
        return self._execute(batch).reshape(len(items), -1).tolist()

    async def is_ready(self) -> bool:
        if self._closing:
            return False
        return self._breaker.state == "closed" or (
            self._pending is None and self._breaker.available(asyncio.get_running_loop().time())
        )

    async def execute(self, rows: Rows, deadline: float, *, tenant: str | None = None) -> Rows:
        size = self.spec.max_batch_size
        if 0 < len(rows) <= size:
            return await self.infer_batch(rows, deadline=deadline, tenant=tenant)
        outputs = []
        for start in range(0, len(rows), size):
            chunk = rows[start : start + size]
            outputs.extend(await self.infer_batch(chunk, deadline=deadline, tenant=tenant))
        return outputs

    async def infer(self, item: list[float], *, deadline: float) -> list[float]:
        return (await self.infer_batch([item], deadline=deadline))[0]

    async def infer_batch(
        self, items: Sequence[list[float]], *, deadline: float, tenant: str | None = None
    ) -> Rows:
        # The queue checks its own deadline, size and shutdown state. Probes run directly.
        if self._batcher is not None and self._breaker.state == "closed":
            return await self._batcher.submit(items, deadline, tenant=tenant)
        loop = asyncio.get_running_loop()
        if deadline <= loop.time():
            raise TimeoutError
        if self._closing:
            raise BackendBusy
        if not 1 <= len(items) <= self.spec.max_batch_size:
            raise ValueError("Batch exceeds deployment capacity")
        async with asyncio.timeout_at(deadline):
            outputs = await self._run_batch(items)
            if loop.time() >= deadline:
                raise TimeoutError
            return outputs

    async def _run_batch(self, items: Sequence[list[float]]) -> Rows:
        loop = asyncio.get_running_loop()
        now = loop.time()
        if self._pending is not None and self._breaker.available(now):
            raise BackendBusy
        self._breaker.start(now)
        reply = loop.create_future()
        cutoff = now + self.spec.execution_timeout_seconds

        def finish(worker: asyncio.Future[Rows] | None = None) -> None:
            # The timer can answer first. Only native completion releases the slot.
            error = None
            if worker is not None:
                self._pending = None
                error = worker.exception() if not worker.cancelled() else BackendFailure()
                if timer.cancelled():
                    return  # Late result consumed. The timeout already counted.
            timer.cancel()
            ended = loop.time()
            if worker is None or ended >= cutoff or isinstance(error, TimeoutError):
                outcome = "timeout"
                self._failed(reply, ExecutionTimeout())
            elif error is not None:
                outcome = "failure"
                self._failed(reply, BackendFailure())
            else:
                outcome = "success"
                self._breaker.succeed()
                if not reply.done():
                    reply.set_result(worker.result())
            if self._metrics is not None:
                self._metrics.executions[self.spec.backend, outcome] += 1
                self._metrics.execution_time.observe(ended - now)
                self._metrics.batch_size.observe(len(items))

        with step("execute", rows=len(items), backend=self.spec.backend.value):
            try:
                self._pending = loop.run_in_executor(None, self._predict, items)
            except RuntimeError:
                self._failed(reply, BackendFailure())
                return await reply
            timer = loop.call_at(cutoff, finish)
            self._pending.add_done_callback(finish)
            return await reply

    def _failed(self, reply: asyncio.Future, error: Exception) -> None:
        now = asyncio.get_running_loop().time()
        self._breaker.fail(now)
        if not reply.done():
            reply.set_exception(error)
        if self._breaker.state == "open" and self._batcher is not None:
            self._batcher.reject_waiting(CircuitOpen(self._breaker.cooldown))

    def stop_accepting(self) -> None:
        """Reject new and waiting work without interrupting an active calculation."""
        self._closing = True
        if self._batcher is not None:
            self._batcher.stop_accepting()

    async def aclose(self) -> None:
        self.stop_accepting()
        if self._batcher is not None:
            await self._batcher.aclose()
        pending = self._pending
        if pending is not None:
            await asyncio.gather(asyncio.shield(pending), return_exceptions=True)
        self._run = None
