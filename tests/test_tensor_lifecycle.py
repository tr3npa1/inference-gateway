import asyncio
from threading import Event

import pytest

from inference_gateway.deployments import Deployment
from inference_gateway.serving import BackendBusy


@pytest.mark.parametrize(("size", "window_ms"), [(2, 0), (1, 60_000)])
def test_cancelled_caller_keeps_slot_until_worker_finishes(size: int, window_ms: int) -> None:
    pytest.importorskip("numpy")
    from inference_gateway.tensor import TensorBackend

    started, release = Event(), Event()

    def run(batch):
        started.set()
        if not release.wait(timeout=5):
            raise RuntimeError("Worker timed out waiting for test release")
        return batch

    spec = Deployment(
        version="1",
        backend="onnx",
        artifact="unused",
        input_contract="scalar-v1",
        output_contract="scalar-v1",
        input_shape=(1,),
        output_shape=(1,),
        max_batch_size=size,
    )

    async def exercise() -> None:
        backend = TensorBackend(spec, run, batch_window_ms=window_ms)
        now = asyncio.get_running_loop().time
        with pytest.raises(TimeoutError):
            await backend.infer([1.0], deadline=now() - 1)
        task = asyncio.create_task(backend.infer([1.0], deadline=now() + 10))
        try:
            assert await asyncio.to_thread(started.wait, 3)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            with pytest.raises(BackendBusy):
                await backend.infer([2.0], deadline=now() + 10)
        finally:
            release.set()
            await backend.aclose()
        assert not await backend.is_ready()

    asyncio.run(exercise())
