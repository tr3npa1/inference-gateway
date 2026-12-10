"""One loaded FP32 tensor model, with one bounded execution slot."""

import asyncio
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Self

import numpy as np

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
    def __init__(self, spec: Deployment, run: Runner):
        self.spec = spec
        self._run: Runner | None = run
        self._closing = False
        self._pending: asyncio.Future | None = None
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
    def load(cls, spec: Deployment, artifact: Path) -> Self:
        factory = onnx_runner if spec.backend == BackendKind.ONNX else torch_runner
        backend = cls(spec, factory(spec, artifact))
        for size in sorted({1, spec.max_batch_size}):
            backend._execute(np.zeros((size, *spec.input_shape), dtype=np.float32))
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
        return not self._closing

    async def infer(self, item: list[float], *, deadline: float) -> list[float]:
        return (await self.infer_batch([item], deadline=deadline))[0]

    def _release(self, done: asyncio.Future) -> None:
        if not done.cancelled():
            done.exception()
        if self._pending is done:
            self._pending = None

    async def infer_batch(
        self, items: Sequence[list[float]], *, deadline: float
    ) -> list[list[float]]:
        loop = asyncio.get_running_loop()
        if deadline <= loop.time():
            raise TimeoutError
        if self._closing or (self._pending is not None and not self._pending.done()):
            raise BackendBusy
        if not 1 <= len(items) <= self.spec.max_batch_size:
            raise ValueError("Batch exceeds deployment capacity")
        pending = loop.run_in_executor(None, self._predict, items)
        self._pending = pending
        pending.add_done_callback(self._release)
        try:
            async with asyncio.timeout_at(deadline):
                return await asyncio.shield(pending)
        except TimeoutError:
            raise
        except Exception as exc:
            logging.getLogger(__name__).exception("Tensor execution failed")
            raise BackendFailure from exc

    async def aclose(self) -> None:
        self._closing = True
        pending = self._pending
        if pending is not None:
            await asyncio.gather(asyncio.shield(pending), return_exceptions=True)
        self._run = None
