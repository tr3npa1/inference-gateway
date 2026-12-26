import asyncio
from threading import Event

import httpx
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from serving.batcher import BackendBusy, BackendFailure, DynamicBatcher, coalesce
from serving.tensor import TensorBackend


@pytest.mark.anyio
async def test_shared_read_detaches_before_io_and_survives_one_cancellation():
    pending = {}
    started, release = asyncio.Event(), asyncio.Event()

    async def read(items):
        started.set()
        await release.wait()
        return list(items)

    first, second = [asyncio.create_task(coalesce(pending, "key", read, {i: None})) for i in (1, 2)]
    await started.wait()
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert not pending
    release.set()
    assert await coalesce(pending, "key", read, {3: None}) == [3]
    assert await second == [1, 2]


@pytest.mark.anyio
async def test_partial_batch_flushes_on_window_or_urgent_deadline():
    loop = asyncio.get_running_loop()
    calls = []

    async def run(rows):
        calls.append(loop.time())
        return list(rows)

    partial = DynamicBatcher(run, 4, 10)
    start = loop.time()
    assert await partial.submit([[1.0]], start + 5) == [[1.0]]
    assert calls[0] >= start + 0.010
    urgent = DynamicBatcher(run, 4, 60_000)
    async with asyncio.timeout(2):
        assert await urgent.submit([[2.0]], loop.time() + 10) == [[2.0]]


@pytest.mark.anyio
async def test_tenant_boundary_flushes_immediately_without_reordering():
    batches = []

    async def run(rows):
        batches.append([row[0] for row in rows])
        return list(rows)

    queue = DynamicBatcher(run, 2, 60_000)
    deadline = asyncio.get_running_loop().time() + 120
    async with asyncio.timeout(2):
        await asyncio.gather(
            *(queue.submit([[i]], deadline, tenant=t) for i, t in enumerate(("a", "b", "a", "a")))
        )
    assert batches == [[0], [1], [2, 3]]


@pytest.mark.anyio
async def test_fifo_capacity_and_cancelled_queued_row():
    started, release, batches, run = blocked_runner()
    batcher = DynamicBatcher(run, 2, 30_000)
    deadline = asyncio.get_running_loop().time() + 60
    async with asyncio.timeout(5):
        first = asyncio.create_task(batcher.submit([[0.0], [1.0]], deadline))
        await started.wait()
        dropped = asyncio.create_task(batcher.submit([[-1.0]], deadline))
        queued = [asyncio.create_task(batcher.submit([[float(i)]], deadline)) for i in (2, 3, 4)]
        await asyncio.sleep(0)
        dropped.cancel()
        with pytest.raises(asyncio.CancelledError):
            await dropped
        # One space is free. Neither row of this two-row chunk may be admitted.
        with pytest.raises(BackendBusy):
            await batcher.submit([[98.0], [99.0]], deadline)
        queued.append(asyncio.create_task(batcher.submit([[5.0]], deadline)))
        release.set()
        assert await first == [[0.0], [1.0]]
        assert await asyncio.gather(*queued) == [[[2.0]], [[3.0]], [[4.0]], [[5.0]]]
    assert batches == [[[0.0], [1.0]], [[2.0], [3.0]], [[4.0], [5.0]]]


def blocked_runner():
    started, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def run(rows):
        calls.append(list(rows))
        started.set()
        await release.wait()
        return list(rows)

    return started, release, calls, run


@pytest.mark.anyio
async def test_expired_caller_does_not_cancel_shared_execution():
    started, release, calls, run = blocked_runner()

    batcher = DynamicBatcher(run, 2, 3)
    now = asyncio.get_running_loop().time
    async with asyncio.timeout(5):
        short = asyncio.create_task(batcher.submit([[1.0]], now() + 0.25))
        survivor = asyncio.create_task(batcher.submit([[2.0]], now() + 10))
        await started.wait()
        with pytest.raises(TimeoutError):
            await short
        assert not survivor.done()
        waiting = asyncio.create_task(batcher.submit([[3.0]], now() + 10))
        await asyncio.sleep(0)
        closing = asyncio.create_task(batcher.aclose())
        with pytest.raises(BackendBusy):
            await waiting
        assert not closing.done()
        release.set()
        assert await survivor == [[2.0]]
        await closing
    assert calls == [[[1.0], [2.0]]]


@pytest.mark.anyio
async def test_failed_execution_reaches_all_callers_and_next_batch_can_run():
    async def run(rows):
        if rows[0][0] < 0:
            raise BackendFailure("test execution failure")
        return list(rows)

    batcher = DynamicBatcher(run, 2, 5)
    deadline = asyncio.get_running_loop().time() + 5
    errors = await asyncio.gather(
        batcher.submit([[-1.0]], deadline),
        batcher.submit([[1.0]], deadline),
        return_exceptions=True,
    )
    assert all(isinstance(error, BackendFailure) for error in errors)
    assert await batcher.submit([[2.0]], deadline) == [[2.0]]


@pytest.mark.parametrize("size,window_ms", [(1, 0), (4, 0), (4, 60_000)])
@pytest.mark.anyio
async def test_burst_respects_queue_capacity_and_execution_order(size, window_ms):
    started, release, calls, run = blocked_runner()

    queue = DynamicBatcher(run, size, window_ms, queue_batches=3)
    deadline = asyncio.get_running_loop().time() + 120
    async with asyncio.timeout(5):
        first = asyncio.create_task(queue.submit([[0.0]] * size, deadline))
        await started.wait()
        try:
            rows = [[float(i)] for i in range(1, 33)]
            tasks = [asyncio.create_task(queue.submit([row], deadline)) for row in rows]
            await asyncio.sleep(0)
            capacity = 3 * size
            with pytest.raises(BackendBusy):
                await queue.submit([[99.0]], deadline)
            assert len(calls) == 1
        finally:
            release.set()
        await first
        results = await asyncio.gather(*tasks, return_exceptions=True)
        assert results[:capacity] == [[row] for row in rows[:capacity]]
        assert all(isinstance(error, BackendBusy) for error in results[capacity:])
        step = size if window_ms else 1
        assert calls[1:] == [rows[i : i + step] for i in range(0, capacity, step)]
        await queue.aclose()


@pytest.fixture(params=["manifest", "registry"])
def targets(request, manifest, monkeypatch):
    monkeypatch.setenv("GATEWAY_BATCH_WINDOW_MS", "120000")
    monkeypatch.setenv("GATEWAY_TIMEOUT_SECONDS", "180")
    if request.param == "manifest":
        monkeypatch.setenv("GATEWAY_MODEL_MANIFEST", str(manifest))
        return "affine", "affine-torch", "1"
    register = request.getfixturevalue("register")
    name = register(active="2").split("/")[-1]
    return name, name, "2"


@pytest.mark.anyio
async def test_concurrent_http_requests_share_real_execution(targets, monkeypatch, request_logs):
    onnx_name, torch_name, torch_version = targets
    calls = []
    original = TensorBackend._predict

    def record(backend, rows):
        calls.append((backend.spec.backend.value, sorted(row[0] for row in rows)))
        return original(backend, rows)

    monkeypatch.setattr(TensorBackend, "_predict", record)
    app = create_app()

    async def check(client, model, pin, kind, version, start):
        base = f"/v1/models/{model}/predict"
        rows = [[start + i, 0, 0, 1] for i in range(8)]
        single, batch = await asyncio.gather(
            client.post(base, json={"input": rows[0], **pin}),
            client.post(base + "-batch", json={"inputs": [*rows[1:4], [0], *rows[4:]], **pin}),
        )
        assert single.status_code == batch.status_code == 200
        first, packed = single.json(), batch.json()
        assert first["request_id"] != packed["request_id"]
        results = packed["results"]
        assert results.pop(3)["error"]["code"] == "invalid_shape"
        combined = [first, *results]
        assert [r["output"] for r in combined] == [[row[0], -1.0] for row in rows]
        for result in combined:
            execution = result["execution"]
            assert (execution["model"], execution["version"], execution["backend"]) == (
                model,
                version,
                kind,
            )

    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            async with asyncio.timeout(45):
                await asyncio.gather(
                    check(client, onnx_name, {"version": "1"}, "onnx", "1", 0),
                    check(client, torch_name, {}, "pytorch", torch_version, 10),
                )
            metrics = (await client.get("/metrics")).text
            assert "gateway_prediction_duration_seconds_count 4\n" in metrics
            assert "gateway_execution_duration_seconds_count 2\n" in metrics
            assert 'gateway_batch_size_rows_bucket{le="4"} 0\n' in metrics
            assert 'gateway_batch_size_rows_bucket{le="8"} 2\n' in metrics
            assert 'gateway_batch_size_rows_bucket{le="+Inf"} 2\n' in metrics
            assert "gateway_batch_size_rows_sum 16\n" in metrics
    assert sorted(calls) == [("onnx", list(range(8))), ("pytorch", list(range(10, 18)))]
    by_backend = {}
    for entry in request_logs[:4]:
        steps = {s["name"]: s for s in entry["steps"]}
        assert steps["queue"]["duration_ms"] >= 0
        assert steps["execute"]["rows"] == 8
        by_backend.setdefault(steps["execute"]["backend"], []).append(steps["queue"]["batch_id"])
    assert len({ids[0] for ids in by_backend.values()}) == 2
    assert all(len(ids) == 2 and ids[0] == ids[1] for ids in by_backend.values())


@pytest.mark.anyio
async def test_queue_overload_is_local_and_recovers(targets, monkeypatch):
    monkeypatch.setenv("GATEWAY_BATCH_WINDOW_MS", "0")
    monkeypatch.setenv("GATEWAY_QUEUE_BATCHES", "1")
    onnx_name, torch_name, _ = targets
    started, release = Event(), Event()
    original = TensorBackend._predict
    executions = []

    def hold_first(backend, rows):
        if backend.spec.backend.value == "onnx":
            executions.append([row[0] for row in rows])
            if len(executions) == 1:
                started.set()
                if not release.wait(timeout=30):
                    raise RuntimeError("Timed out waiting for queue verification")
        return original(backend, rows)

    monkeypatch.setattr(TensorBackend, "_predict", hold_first)
    app = create_app()
    base = f"/v1/models/{onnx_name}/predict"

    async with asyncio.timeout(60):
        transport = httpx.ASGITransport(app=app)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:

                async def predict(value):
                    body = {"version": "1", "input": [value, 0, 0, 1]}
                    return await client.post(base, json=body)

                first = asyncio.create_task(predict(0))
                try:
                    assert await asyncio.to_thread(started.wait, 15)
                    burst = [asyncio.create_task(predict(i)) for i in range(1, 10)]
                    done, waiting = await asyncio.wait(
                        burst, timeout=10, return_when=asyncio.FIRST_COMPLETED
                    )
                    assert len(done) == 1 and len(waiting) == 8
                    rejected = done.pop().result()
                    assert rejected.status_code == 503
                    assert rejected.json()["code"] == "backend_busy"
                    assert rejected.json()["request_id"] == rejected.headers["X-Request-ID"]
                    other = await client.post(
                        f"/v1/models/{torch_name}/predict", json={"input": [1, 2, 3, 4]}
                    )
                    assert other.status_code == 200 and other.json()["output"] == [5, -1]
                    assert executions == [[0]]
                finally:
                    release.set()
                assert (await first).status_code == 200
                responses = await asyncio.gather(*burst)
                accepted = []
                for i, response in enumerate(responses, 1):
                    if response is not rejected:
                        assert response.status_code == 200
                        assert response.json()["output"] == [i, -1]
                        accepted.append([i])
                assert sorted(executions[1:]) == accepted
                assert (await predict(10)).json()["output"] == [10, -1]


@pytest.mark.parametrize("reason", ["disconnect", "deadline"])
@pytest.mark.anyio
async def test_one_caller_leaves_shared_prediction(manifest, reason, monkeypatch):
    monkeypatch.setenv("GATEWAY_MODEL_MANIFEST", str(manifest))
    monkeypatch.setenv("GATEWAY_TIMEOUT_SECONDS", "1" if reason == "deadline" else "30")
    monkeypatch.setenv("GATEWAY_BATCH_WINDOW_MS", "500")
    app = create_app()
    started, release = Event(), Event()
    calls = []
    original = TensorBackend._predict

    def hold(backend, rows):
        calls.append(list(rows))
        started.set()
        if not release.wait(timeout=10):
            raise RuntimeError("Shared prediction was never released")
        return original(backend, rows)

    monkeypatch.setattr(TensorBackend, "_predict", hold)

    async with asyncio.timeout(15):
        left = asyncio.Event()

        async def connection(scope, receive, send):
            # Deliver the real request body, then simulate a dropped TCP connection.
            complete = False

            async def read():
                nonlocal complete
                if complete:
                    await left.wait()
                    return {"type": "http.disconnect"}
                message = await receive()
                complete = not message.get("more_body", False)
                return message

            await app(scope, read, send)

        async with app.router.lifespan_context(app):
            backend = app.state.deployments["affine"].primary
            transport = httpx.ASGITransport(app=connection)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                survivor = asyncio.create_task(
                    backend.infer_batch(
                        [[1, 2, 3, 4]] * 7, deadline=asyncio.get_running_loop().time() + 20
                    )
                )
                departing = asyncio.create_task(
                    client.post("/v1/models/affine/predict", json={"input": [7, 0, 1, 2]})
                )
                try:
                    assert await asyncio.to_thread(started.wait, 5)
                    if reason == "disconnect":
                        left.set()
                    response = await asyncio.wait_for(departing, 3)
                    if reason == "disconnect":
                        assert response.status_code == 499
                    else:
                        assert response.status_code == 504
                        assert response.json()["code"] == "deadline_exceeded"
                        assert response.json()["request_id"] == response.headers["X-Request-ID"]
                    assert not survivor.done()
                finally:
                    release.set()
                assert await survivor == [[5, -1]] * 7
                assert calls == [[[1, 2, 3, 4]] * 7 + [[7, 0, 1, 2]]]


@pytest.mark.anyio
async def test_shutdown_rejects_waiting_rows_before_draining_active_models(targets, monkeypatch):
    onnx, torch, _ = targets
    app = create_app()
    active, release = Event(), Event()
    original = TensorBackend._predict
    submit = DynamicBatcher.submit
    queued = asyncio.Event()

    def hold(backend, rows):
        assert backend.spec.backend.value == "pytorch"
        active.set()
        if not release.wait(timeout=20):
            raise RuntimeError("Shutdown did not release the active model")
        return original(backend, rows)

    async def observe(batcher, items, deadline, *, tenant):
        if len(items) == 1:
            queued.set()
        return await submit(batcher, items, deadline, tenant=tenant)

    monkeypatch.setattr(TensorBackend, "_predict", hold)
    monkeypatch.setattr(DynamicBatcher, "submit", observe)

    async with asyncio.timeout(35):
        ready, stop = asyncio.Event(), asyncio.Event()

        async def serve():
            async with app.router.lifespan_context(app):
                ready.set()
                await stop.wait()

        service = asyncio.create_task(serve())
        await ready.wait()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            url = f"/v1/models/{onnx}/predict"
            body = {"input": [1, 2, 3, 4], "version": "1"}
            try:
                waiting = asyncio.create_task(client.post(url, json=body))
                await queued.wait()
                running = asyncio.create_task(
                    client.post(
                        f"/v1/models/{torch}/predict-batch", json={"inputs": [body["input"]] * 8}
                    )
                )
                assert await asyncio.to_thread(active.wait, 10)
                stop.set()
                rejected = await asyncio.wait_for(waiting, 3)
                assert rejected.status_code == 503 and rejected.json()["code"] == "backend_busy"
                assert (await client.get("/health/ready")).status_code == 503
                late = await client.post(url, json=body)
                assert late.status_code == 503 and late.json()["code"] == "unavailable"
                assert not service.done() and not running.done()
            finally:
                stop.set()
                release.set()
                await service
            assert [row["output"] for row in (await running).json()["results"]] == [[5, -1]] * 8


def test_breaker_isolates_a_failed_version(targets, monkeypatch):
    onnx_name, torch_name, _ = targets
    monkeypatch.setenv("GATEWAY_BATCH_WINDOW_MS", "0")
    monkeypatch.setenv("GATEWAY_QUEUE_BATCHES", "1")
    original = TensorBackend._predict
    attempts = []

    def fail_onnx(backend, rows):
        if backend.spec.backend == "onnx":
            attempts.append(len(rows))
            raise RuntimeError("private failure detail")
        return original(backend, rows)

    monkeypatch.setattr(TensorBackend, "_predict", fail_onnx)
    base = f"/v1/models/{onnx_name}/predict"
    row = [1, 2, 3, 4]
    with TestClient(create_app()) as client:
        for _ in range(3):
            response = client.post(base + "-batch", json={"version": "1", "inputs": [row, row]})
            assert response.status_code == 502 and response.json()["code"] == "backend_failure"
            assert "private failure detail" not in response.text
        blocked = client.post(base, json={"version": "1", "input": row})
        assert blocked.status_code == 503 and blocked.json()["code"] == "circuit_open"
        assert blocked.json()["request_id"] == blocked.headers["X-Request-ID"]
        assert attempts == [2, 2, 2]
        healthy = client.post(f"/v1/models/{torch_name}/predict", json={"input": row})
        assert healthy.status_code == 200 and healthy.json()["output"] == [5, -1]
        assert client.get("/health/ready").status_code == 200
