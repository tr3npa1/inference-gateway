import asyncio
import json
from itertools import islice
from threading import Event
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from monitoring.metrics import Metrics
from reliability.circuit_breaker import CircuitBreaker, CircuitOpen, ExecutionTimeout
from serving.batcher import BackendBusy, BackendFailure
from serving.tensor import Deployment, TensorBackend


def test_probe_failure_restarts_cooldown_and_success_clears_streak():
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


def make_backend(run, *, size=2, window=0, **options):
    pytest.importorskip("numpy")

    spec = Deployment(
        version="1",
        backend="onnx",
        artifact="unused",
        input_contract="scalar",
        output_contract="scalar",
        input_shape=(1,),
        output_shape=(1,),
        max_batch_size=size,
        failure_threshold=1,
        **options,
    )
    return TensorBackend(spec, run, batch_window_ms=window)


@pytest.mark.anyio
async def test_shared_failure_rejects_waiters_then_allows_one_probe():
    started, release = Event(), Event()
    batches = []

    def run(batch):
        batches.append(batch.tolist())
        started.set()
        assert release.wait(5)
        if len(batches) == 1:
            raise ValueError("failed batch")
        return batch

    async with asyncio.timeout(10):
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


@pytest.mark.anyio
async def test_execution_timeout_holds_slot_and_discards_late_success():
    release = Event()

    def slow(batch):
        assert release.wait(5)
        return batch

    backend = make_backend(slow, execution_timeout_seconds=0.1)
    backend._metrics = Metrics()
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
        assert backend._metrics.executions == {("onnx", "timeout"): 1}
    finally:
        release.set()
        await backend.aclose()


@pytest.mark.anyio
async def test_caller_deadline_does_not_decide_probe_outcome():
    release = Event()

    def slow(batch):
        assert release.wait(5)
        return batch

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


def test_http_timeout_skips_execution_but_allows_cached_answers(
    cached_manifest, memory_cache, monkeypatch
):
    specs = json.loads(cached_manifest.read_text())
    specs["affine"].update(failure_threshold=1, execution_timeout_seconds=0.25, cooldown_seconds=15)
    cached_manifest.write_text(json.dumps(specs))
    base = "/v1/models/affine/predict"
    row = {"input": [1, 2, 3, 4]}
    release = Event()
    with TestClient(create_app()) as client:
        client.app.state.cache = memory_cache
        backend = client.app.state.deployments["affine"].primary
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
            metrics = client.get("/metrics").text
            assert 'gateway_executions_total{backend="onnx",outcome="timeout"} 1\n' in metrics
            assert "gateway_execution_duration_seconds_count 2\n" in metrics
            slow.assert_called_once()
        finally:
            release.set()


@pytest.mark.parametrize(("size", "window_ms"), [(2, 0), (1, 60_000)])
@pytest.mark.anyio
async def test_cancelled_caller_keeps_slot_until_worker_finishes(size, window_ms):
    pytest.importorskip("numpy")

    started, release = Event(), Event()

    def run(batch):
        started.set()
        if not release.wait(timeout=5):
            raise RuntimeError("Worker timed out waiting for test release")
        return batch

    backend = make_backend(run, size=size, window=window_ms)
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


URL = "/v1/models/affine/predict"
ROW = [1, 2, 3, 4]


@pytest.mark.parametrize(
    "change",
    [
        {"version": "1"},
        {"input_contract": "reordered"},
        {"output_contract": "different-units"},
        {"fallback": {}},
    ],
)
def test_unsafe_manifest_fails_before_ready(fallback_manifest, change):
    specs = json.loads(fallback_manifest.read_text())
    specs["affine"]["fallback"].update(change)
    fallback_manifest.write_text(json.dumps(specs))
    app = create_app()
    with pytest.raises(ValueError, match="fallback"), TestClient(app):
        pass
    assert app.state.ready is False


@pytest.mark.parametrize(
    ("attribute", "change"),
    [
        ("spec", {"input_shape": (2, 2)}),
        ("spec", {"output_shape": (1, 2)}),
        ("capabilities", {"precision": "fp16"}),
    ],
)
def test_spare_is_rechecked_before_dispatch(fallback_manifest, attribute, change):
    with TestClient(create_app()) as client:
        route = client.app.state.deployments["affine"]
        primary, spare = route.primary, route.fallback
        primary._predict = Mock(side_effect=ValueError)
        # Same element counts are insufficient if a loaded adapter's interface differs.
        setattr(spare, attribute, getattr(spare, attribute).model_copy(update=change))
        spare.infer_batch = AsyncMock()
        response = client.post(URL, json={"input": ROW})
        assert response.status_code == 503 and response.json()["code"] == "fallback_unavailable"
        spare.infer_batch.assert_not_awaited()


def test_fallback_preserves_pins_cache_and_recovery(
    fallback_manifest, memory_cache, monkeypatch, request_logs
):
    with TestClient(create_app()) as client:
        client.app.state.cache = memory_cache
        primary = client.app.state.deployments["affine"].primary
        original = primary._predict
        warm = {"input": [0, 0, 0, 0]}
        assert client.post(URL, json=warm).headers["X-Cache"] == "MISS"
        failing = Mock(side_effect=RuntimeError("private error"))
        monkeypatch.setattr(primary, "_predict", failing)
        for expected in ("MISS", "HIT"):
            reply = client.post(URL, json={"input": ROW})
            assert reply.status_code == 200 and reply.headers["X-Cache"] == expected
            data = reply.json()
            assert data["request_id"] == reply.headers["X-Request-ID"]
            assert data["output"] == [5, -1]
            assert data["execution"] == {
                "model": "affine",
                "version": "2",
                "backend": "pytorch",
                "runtime": "torch-cpu",
                "device": "cpu",
                "precision": "fp32",
                "fallback_used": True,
            }
        failing.assert_called_once()
        cached = client.post(URL, json=warm)
        assert cached.headers["X-Cache"] == "HIT"
        assert cached.json()["execution"]["fallback_used"] is False
        assert request_logs[-1]["cache"] == "HIT"
        assert not any(s["name"] == "execute" for s in request_logs[-1]["steps"])
        rescued = {s["name"]: s for s in request_logs[1]["steps"]}
        assert rescued["primary"]["failed"] and rescued["fallback"]["version"] == "2"
        assert "private error" not in json.dumps(request_logs)
        pinned = client.post(URL, json={"version": "1", "input": ROW})
        assert pinned.status_code == 503 and pinned.json()["code"] == "circuit_open"
        spare = client.post(URL, json={"version": "2", "input": ROW})
        assert spare.headers["X-Cache"] == "HIT"
        assert spare.json()["execution"]["fallback_used"] is False
        monkeypatch.setattr(primary, "_predict", original)
        primary._breaker.retry_at = 0
        recovered = client.post(URL, json={"input": ROW})
        assert recovered.headers["X-Cache"] == "MISS"
        assert recovered.json()["execution"]["version"] == "1"
        assert recovered.json()["execution"]["fallback_used"] is False


def test_late_chunk_failure_replays_valid_rows_on_one_spare(fallback_manifest, monkeypatch):
    with TestClient(create_app()) as client:
        route = client.app.state.deployments["affine"]
        primary, spare = route.primary, route.fallback
        fail_second = Mock(side_effect=[[[99, 99]] * 8, ValueError("second chunk")])
        monkeypatch.setattr(primary, "_predict", fail_second)
        run = Mock(wraps=spare._predict)
        monkeypatch.setattr(spare, "_predict", run)
        rows = [[i, 0, 0, 1] for i in range(9)]
        batch = {"inputs": [*rows[:2], [1], *rows[2:]]}
        response = client.post(URL + "-batch", json=batch)
        assert response.status_code == 200
        results = response.json()["results"]
        assert results.pop(2)["error"]["code"] == "invalid_shape"
        assert [item["output"] for item in results] == [[i, -1] for i in range(9)]
        assert all(item["execution"]["fallback_used"] for item in results)
        assert all(item["execution"]["version"] == "2" for item in results)
        assert [len(call.args[0]) for call in run.call_args_list] == [2, 2, 2, 2, 1]
        pinned = client.post(URL + "-batch", json=batch | {"version": "1"})
        assert pinned.status_code == 503 and pinned.json()["code"] == "circuit_open"


def test_busy_invalid_and_expired_requests_do_not_switch(fallback_manifest, monkeypatch):
    with TestClient(create_app()) as client:
        route = client.app.state.deployments["affine"]
        primary, spare = route.primary, route.fallback
        run = AsyncMock(side_effect=[BackendBusy(), TimeoutError()])
        monkeypatch.setattr(primary, "infer_batch", run)
        other = AsyncMock()
        monkeypatch.setattr(spare, "infer_batch", other)
        assert client.post(URL, json={"input": [1]}).status_code == 422
        assert client.post(URL, json={"version": "9", "input": ROW}).status_code == 404
        assert client.post(URL, json={"input": ROW}).json()["code"] == "backend_busy"
        assert client.post(URL, json={"input": ROW}).json()["code"] == "deadline_exceeded"
        other.assert_not_awaited()


def test_execution_timeout_uses_remaining_budget(fallback_manifest, monkeypatch):
    specs = json.loads(fallback_manifest.read_text())
    specs["affine"]["execution_timeout_seconds"] = 0.1
    fallback_manifest.write_text(json.dumps(specs))
    release = Event()
    with TestClient(create_app()) as client:
        route = client.app.state.deployments["affine"]
        primary, spare = route.primary, route.fallback
        monkeypatch.setattr(primary, "_predict", lambda rows: release.wait(5) and [[0, 0]])
        for backend in (primary, spare):
            monkeypatch.setattr(backend, "infer_batch", AsyncMock(wraps=backend.infer_batch))
        try:
            reply = client.post(URL, json={"input": ROW})
            assert reply.json()["execution"]["fallback_used"] and reply.json()["output"] == [5, -1]
            assert primary.infer_batch.await_args.kwargs == spare.infer_batch.await_args.kwargs
            assert primary._pending is not None and primary._breaker.state == "open"
        finally:
            release.set()


def test_two_failures_stop_after_one_retry(fallback_manifest, monkeypatch):
    with TestClient(create_app()) as client:
        fail = Mock(side_effect=RuntimeError("private runtime failure"))
        monkeypatch.setattr(client.app.state.deployments["affine"].primary, "_predict", fail)
        monkeypatch.setattr(client.app.state.deployments["affine"].fallback, "_predict", fail)
        for status, code in [(502, "backend_failure"), (503, "circuit_open")]:
            response = client.post(URL, json={"input": ROW})
            assert response.status_code == status and response.json()["code"] == code
            assert response.headers["X-Request-ID"] == response.json()["request_id"]
            assert "private" not in response.text
        assert int(response.headers["Retry-After"]) > 0
        assert fail.call_count == 2


@pytest.mark.anyio
async def test_fallback_burst_respects_spare_capacity_and_recovers(fallback_manifest, monkeypatch):
    monkeypatch.setenv("GATEWAY_QUEUE_BATCHES", "1")
    monkeypatch.setenv("GATEWAY_BATCH_WINDOW_MS", "0")
    app = create_app()
    started, release = Event(), Event()

    async with asyncio.timeout(25):
        async with app.router.lifespan_context(app):
            primary = app.state.deployments["affine"].primary
            spare = app.state.deployments["affine"].fallback
            primary._predict = Mock(side_effect=ValueError)
            original = spare._predict

            def hold(rows):
                started.set()
                assert release.wait(15)
                return original(rows)

            spare._predict = hold
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:

                async def send(i):
                    return await client.post(URL, json={"input": [i, 0, 0, 1]})

                first = asyncio.create_task(send(0))
                try:
                    assert await asyncio.to_thread(started.wait, 5)
                    # One calculation in flight, two waiting slots and 62 excess requests.
                    burst = [asyncio.create_task(send(i)) for i in range(1, 65)]
                    for result in islice(asyncio.as_completed(burst, timeout=10), 62):
                        refused = await result
                        assert refused.status_code == 503
                        assert refused.json()["code"] == "backend_busy"
                    assert sum(not task.done() for task in burst) == 2
                finally:
                    release.set()
                replies = await asyncio.gather(first, *burst)
                assert len({r.headers["X-Request-ID"] for r in replies}) == 65
                accepted = [(i, r.json()) for i, r in enumerate(replies) if r.status_code == 200]
                assert len(accepted) == 3
                for i, reply in accepted:
                    assert reply["output"] == [i, -1] and reply["execution"]["fallback_used"]
                assert (await send(65)).json()["output"] == [65, -1]
                primary._predict.assert_called_once()
