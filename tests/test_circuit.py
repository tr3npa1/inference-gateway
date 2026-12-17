import asyncio
import json
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from inference_gateway.cache import PredictionCache
from inference_gateway.circuit import CircuitBreaker, CircuitOpen, ExecutionTimeout
from inference_gateway.deployments import Deployment
from inference_gateway.main import create_app
from inference_gateway.serving import BackendBusy, BackendFailure


def test_probe_failure_restarts_cooldown_and_success_clears_streak() -> None:
    breaker = CircuitBreaker(threshold=2, cooldown=5)
    breaker.start(0)
    breaker.fail(1)
    breaker.start(2)
    breaker.succeed()
    breaker.start(3)
    breaker.fail(4)
    breaker.start(5)
    breaker.fail(6)
    with pytest.raises(CircuitOpen) as denied:
        breaker.start(8.1)
    assert denied.value.retry_after == 3
    breaker.start(11)
    assert breaker.state == "half_open"
    with pytest.raises(CircuitOpen):
        breaker.start(12)
    breaker.fail(13)
    with pytest.raises(CircuitOpen):
        breaker.start(17.99)
    breaker.start(18)
    breaker.succeed()
    assert breaker.state == "closed" and breaker.failures == 0


def make_backend(run, *, window=0, **options):
    pytest.importorskip("numpy")
    from inference_gateway.tensor import TensorBackend

    spec = Deployment(
        version="1",
        backend="onnx",
        artifact="unused",
        input_contract="scalar",
        output_contract="scalar",
        input_shape=(1,),
        output_shape=(1,),
        max_batch_size=2,
        failure_threshold=1,
        **options,
    )
    return TensorBackend(spec, run, batch_window_ms=window)


def test_shared_failure_rejects_waiters_then_allows_one_probe() -> None:
    started, release = Event(), Event()
    batches = []

    def run(batch):
        batches.append(batch.tolist())
        started.set()
        assert release.wait(5)
        if len(batches) == 1:
            raise ValueError("failed batch")
        return batch

    async def exercise():
        backend = make_backend(run, window=60_000)
        deadline = asyncio.get_running_loop().time() + 90

        async def send(value):
            return await backend.infer([value], deadline=deadline)

        try:
            active = [asyncio.create_task(send(i)) for i in (1, 2)]
            assert await asyncio.to_thread(started.wait, 3)
            waiting = asyncio.create_task(send(3))
            await asyncio.sleep(0)
            assert not waiting.done()
            release.set()
            results = await asyncio.gather(*active, waiting, return_exceptions=True)
            assert all(isinstance(exc, BackendFailure) for exc in results[:2])
            assert isinstance(results[2], CircuitOpen)
            assert backend._breaker.failures == 1 and not await backend.is_ready()
            started.clear()
            release.clear()
            backend._breaker.retry_at = 0  # Advance only the cooldown, without sleeping.
            probe = asyncio.create_task(send(4))
            assert await asyncio.to_thread(started.wait, 3)
            with pytest.raises(CircuitOpen):
                await send(5)
            release.set()
            assert await probe == [4]
            assert await backend.is_ready()
            assert await asyncio.gather(send(6), send(7)) == [[6], [7]]
            assert batches == [[[1], [2]], [[4]], [[6], [7]]]
        finally:
            release.set()
            await backend.aclose()

    asyncio.run(asyncio.wait_for(exercise(), 10))


def test_execution_timeout_holds_slot_and_discards_late_success() -> None:
    release = Event()

    def slow(batch):
        assert release.wait(5)
        return batch

    async def exercise():
        backend = make_backend(slow, execution_timeout_seconds=0.1)
        deadline = asyncio.get_running_loop().time() + 10
        try:
            with pytest.raises(ExecutionTimeout):
                await backend.infer([1], deadline=deadline)
            with pytest.raises(CircuitOpen):
                await backend.infer([2], deadline=deadline)
            backend._breaker.retry_at = 0
            assert not await backend.is_ready()
            with pytest.raises(BackendBusy):
                await backend.infer([3], deadline=deadline)
            close = asyncio.create_task(backend.aclose())
            await asyncio.sleep(0)
            assert not close.done()
            release.set()
            await close
            assert backend._breaker.state == "open" and backend._breaker.failures == 1
        finally:
            release.set()
            await backend.aclose()

    asyncio.run(exercise())


def test_caller_deadline_does_not_decide_probe_outcome() -> None:
    release = Event()

    def slow(batch):
        assert release.wait(5)
        return batch

    async def exercise():
        backend = make_backend(slow)
        backend._breaker.fail(0)
        backend._breaker.retry_at = 0
        now = asyncio.get_running_loop().time
        try:
            with pytest.raises(TimeoutError) as ended:
                await backend.infer([1], deadline=now() + 0.1)
            assert type(ended.value) is TimeoutError
            assert backend._breaker.state == "half_open"
            with pytest.raises(CircuitOpen):
                await backend.infer([2], deadline=now() + 5)
            release.set()
            await asyncio.wait_for(asyncio.shield(backend._pending), 3)
            assert backend._breaker.state == "closed"
            assert await backend.infer([3], deadline=now() + 5) == [3]
        finally:
            release.set()
            await backend.aclose()

    asyncio.run(exercise())


def test_http_timeout_skips_execution_but_allows_cached_answers(
    cached_manifest: Path, memory_cache: PredictionCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    specs = json.loads(cached_manifest.read_text())
    specs["affine"].update(failure_threshold=1, execution_timeout_seconds=0.25, cooldown_seconds=15)
    cached_manifest.write_text(json.dumps(specs))
    base = "/v1/models/affine/predict"
    row = {"input": [1, 2, 3, 4]}
    release = Event()
    with TestClient(create_app()) as client:
        client.app.state.cache = memory_cache
        backend = client.app.state.deployments["affine"]
        assert client.post(base, json=row).headers["X-Cache"] == "MISS"
        slow = Mock(side_effect=lambda rows: release.wait(5) and [[0, 0]])
        monkeypatch.setattr(backend, "_predict", slow)
        try:
            body = {"input": [4, 3, 2, 1]}
            timeout = client.post(base, json=body)
            assert timeout.status_code == 504 and timeout.json()["code"] == "execution_timeout"
            assert timeout.headers["X-Request-ID"] == timeout.json()["request_id"]
            assert client.post(base, json=row).headers["X-Cache"] == "HIT"
            denied = client.post(base, json=body)
            assert denied.status_code == 503 and denied.json()["code"] == "circuit_open"
            assert 1 <= int(denied.headers["Retry-After"]) <= 15
            slow.assert_called_once()
        finally:
            release.set()
