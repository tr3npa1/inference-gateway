"""One loaded FP32 tensor model, with one bounded execution slot."""

import asyncio
import hashlib
import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Self

import numpy as np

from inference_gateway.batching import DynamicBatcher
from inference_gateway.circuit import CircuitBreaker, CircuitOpen, ExecutionTimeout
from inference_gateway.deployments import Deployment
from inference_gateway.serving import BackendBusy, BackendCapabilities, BackendFailure, BackendKind

type Runner = Callable[[np.ndarray], np.ndarray]


def onnx_runner(spec: Deployment, artifact: Path) -> Runner:
    import onnxruntime as ort

    provider = "CPUExecutionProvider" if spec.device == "cpu" else "CUDAExecutionProvider"
    if provider not in ort.get_available_providers():
        raise ValueError(f"Unavailable ONNX execution provider: {provider}")
    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(artifact), sess_options=options, providers=[provider])
    if session.get_providers()[0] != provider:
        raise ValueError(f"ONNX session did not activate {provider}")
    session.disable_fallback()
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("Tensor serving requires one input and one output")
    for node, shape in ((inputs[0], spec.input_shape), (outputs[0], spec.output_shape)):
        dims = node.shape
        if node.type != "tensor(float)" or dims is None or len(dims) != len(shape) + 1:
            raise ValueError(f"Unexpected type or rank for {node.name}")
        if isinstance(dims[0], int) and (dims[0] != 1 or spec.max_batch_size != 1):
            raise ValueError(f"Incompatible batch dimension for {node.name}")
        if any(isinstance(d, int) and d != size for d, size in zip(dims[1:], shape, strict=True)):
            raise ValueError(f"Incompatible sample shape for {node.name}")

    def run(batch: np.ndarray) -> np.ndarray:
        return session.run([outputs[0].name], {inputs[0].name: batch})[0]

    return run


def torch_runner(spec: Deployment, artifact: Path) -> Runner:
    import torch

    device = torch.device(spec.device)
    model = torch.jit.load(str(artifact), map_location=device).eval()

    def run(batch: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            output = model(torch.from_numpy(batch).to(device))
            return output.detach().cpu().numpy()

    return run


class TensorBackend:
    def __init__(
        self,
        spec: Deployment,
        run: Runner,
        *,
        batch_window_ms: float = 0,
        queue_batches: int | None = None,
    ):
        self.spec = spec
        self.cache_identity: str | None = None
        self._run: Runner | None = run
        self._closing = False
        self._pending: asyncio.Task[None] | None = None
        self._breaker = CircuitBreaker(spec.failure_threshold, spec.cooldown_seconds)
        self._batcher = None
        if queue_batches is not None or (batch_window_ms > 0 and spec.max_batch_size > 1):
            self._batcher = DynamicBatcher(
                self._run_batch,
                spec.max_batch_size,
                batch_window_ms,
                queue_batches=2 if queue_batches is None else queue_batches,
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
    def load(
        cls,
        spec: Deployment,
        artifact: Path,
        *,
        batch_window_ms: float = 0,
        queue_batches: int | None = None,
    ) -> Self:
        factory = onnx_runner if spec.backend == BackendKind.ONNX else torch_runner
        backend = cls(
            spec,
            factory(spec, artifact),
            batch_window_ms=batch_window_ms,
            queue_batches=queue_batches,
        )
        for size in sorted({1, spec.max_batch_size}):
            backend._execute(np.zeros((size, *spec.input_shape), dtype=np.float32))
        if spec.cache_ttl_seconds:
            # The registry already verified the digest. Local manifests only supply a path.
            config = spec.model_dump(
                mode="json",
                exclude={
                    "artifact",
                    "failure_threshold",
                    "cooldown_seconds",
                    "execution_timeout_seconds",
                },
            )
            if "sha256" not in config:
                with artifact.open("rb") as stream:
                    config["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            config["runtime"] = backend.capabilities.model_dump(mode="json")
            backend.cache_identity = hashlib.sha256(
                json.dumps(config, sort_keys=True).encode()
            ).hexdigest()
        return backend

    def _execute(self, batch: np.ndarray) -> np.ndarray:
        if self._run is None:
            raise BackendBusy
        output = self._run(batch)
        if output.shape != (len(batch), *self.spec.output_shape) or output.dtype != np.float32:
            raise ValueError("Output shape or dtype conflicts with deployment")
        if not np.isfinite(output).all():
            raise ValueError("Model produced non-finite values")
        return output

    def _predict(self, items: Sequence[list[float]]) -> list[list[float]]:
        batch = np.asarray(items, dtype=np.float32).reshape(len(items), *self.spec.input_shape)
        return self._execute(batch).reshape(len(items), -1).tolist()

    async def is_ready(self) -> bool:
        if self._closing:
            return False
        return self._breaker.state == "closed" or (
            self._pending is None and self._breaker.available(asyncio.get_running_loop().time())
        )

    async def infer(self, item: list[float], *, deadline: float) -> list[float]:
        return (await self.infer_batch([item], deadline=deadline))[0]

    async def infer_batch(
        self, items: Sequence[list[float]], *, deadline: float
    ) -> list[list[float]]:
        loop = asyncio.get_running_loop()
        if deadline <= loop.time():
            raise TimeoutError
        if self._closing:
            raise BackendBusy
        if not 1 <= len(items) <= self.spec.max_batch_size:
            raise ValueError("Batch exceeds deployment capacity")
        # After a cooldown the first eligible call probes immediately, without collecting peers.
        if self._batcher is not None and self._breaker.state == "closed":
            return await self._batcher.submit(items, deadline)
        async with asyncio.timeout_at(deadline):
            outputs = await self._run_batch(items)
            if loop.time() >= deadline:
                raise TimeoutError
            return outputs

    async def _run_batch(self, items: Sequence[list[float]]) -> list[list[float]]:
        loop = asyncio.get_running_loop()
        now = loop.time()
        if self._pending is not None and self._breaker.available(now):
            raise BackendBusy
        self._breaker.start(now)
        reply = loop.create_future()
        self._pending = asyncio.create_task(self._watch(items, reply))
        return await reply

    async def _watch(
        self, items: Sequence[list[float]], reply: asyncio.Future[list[list[float]]]
    ) -> None:
        """Observe one physical execution even if the caller stops waiting."""
        loop = asyncio.get_running_loop()
        worker = None
        try:
            cutoff = loop.time() + self.spec.execution_timeout_seconds
            worker = loop.run_in_executor(None, self._predict, items)
            async with asyncio.timeout_at(cutoff):
                outputs = await asyncio.shield(worker)
            if loop.time() >= cutoff:
                raise TimeoutError
        except TimeoutError:
            self._failed(reply, ExecutionTimeout())
            # A timed-out native call still owns the slot. Consume even a racing exception.
            if worker is not None:
                await asyncio.gather(worker, return_exceptions=True)
        except Exception:
            logging.getLogger(__name__).exception("Tensor execution failed")
            self._failed(reply, BackendFailure())
        else:
            self._breaker.succeed()
            if not reply.done():
                reply.set_result(outputs)
        finally:
            self._pending = None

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
