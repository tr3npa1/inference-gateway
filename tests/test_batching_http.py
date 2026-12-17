import asyncio
import hashlib
import json
from collections.abc import Iterator
from os import getenv
from pathlib import Path
from threading import Event
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from inference_gateway.batching import DynamicBatcher
from inference_gateway.main import create_app


@pytest.fixture(params=["manifest", "registry"])
def targets(
    request: pytest.FixtureRequest, manifest: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[str, str, str]]:
    monkeypatch.setenv("GATEWAY_BATCH_WINDOW_MS", "120000")
    monkeypatch.setenv("GATEWAY_TIMEOUT_SECONDS", "180")
    if request.param == "manifest":
        monkeypatch.delenv("GATEWAY_DATABASE_URL", raising=False)
        monkeypatch.setenv("GATEWAY_MODEL_MANIFEST", str(manifest))
        yield "affine", "affine-torch", "1"
        return
    url = getenv("GATEWAY_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set GATEWAY_TEST_DATABASE_URL to a migrated test database")
    monkeypatch.setenv("GATEWAY_DATABASE_URL", url)
    monkeypatch.setenv("GATEWAY_ARTIFACT_ROOT", str(manifest.parent))
    monkeypatch.delenv("GATEWAY_MODEL_MANIFEST", raising=False)
    name = f"batching-{uuid4().hex}"
    base = f"/v1/models/{name}"
    specs = json.loads(manifest.read_text())
    engine = create_engine(url)
    try:
        with TestClient(create_app()) as admin:
            assert admin.post("/v1/models", json={"name": name}).status_code == 201
            for label, fixture in (("1", "affine"), ("2", "affine-torch")):
                spec = specs[fixture] | {"version": label}
                data = (manifest.parent / spec["artifact"]).read_bytes()
                spec["sha256"] = hashlib.sha256(data).hexdigest()
                assert admin.post(base + "/versions", json=spec).status_code == 201
            state = {"active_version": "2", "expected_revision": 0}
            assert admin.put(base + "/deployment", json=state).status_code == 200
        yield name, name, "2"
    finally:
        with engine.begin() as conn:
            conn.execute(
                text("UPDATE registry_models SET active_version = NULL WHERE name = :n"),
                {"n": name},
            )
            conn.execute(text("DELETE FROM registry_versions WHERE model = :n"), {"n": name})
            conn.execute(text("DELETE FROM registry_models WHERE name = :n"), {"n": name})
        engine.dispose()


def test_concurrent_http_requests_share_real_execution(
    targets: tuple[str, str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from inference_gateway.tensor import TensorBackend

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

    async def exercise() -> None:
        transport = httpx.ASGITransport(app=app)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                async with asyncio.timeout(45):
                    await asyncio.gather(
                        check(client, onnx_name, {"version": "1"}, "onnx", "1", 0),
                        check(client, torch_name, {}, "pytorch", torch_version, 10),
                    )

    asyncio.run(exercise())
    assert sorted(calls) == [("onnx", list(range(8))), ("pytorch", list(range(10, 18)))]


def test_queue_overload_is_local_and_recovers(
    targets: tuple[str, str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from inference_gateway.tensor import TensorBackend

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

    async def exercise() -> None:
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

    asyncio.run(asyncio.wait_for(exercise(), timeout=60))


@pytest.mark.parametrize("reason", ["disconnect", "deadline"])
def test_one_caller_leaves_shared_prediction(
    manifest: Path, reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from inference_gateway.tensor import TensorBackend

    monkeypatch.delenv("GATEWAY_DATABASE_URL", raising=False)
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

    async def exercise():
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
            backend = app.state.deployments["affine"]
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

    asyncio.run(asyncio.wait_for(exercise(), timeout=15))


def test_shutdown_rejects_waiting_rows_before_draining_active_models(
    targets: tuple[str, str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from inference_gateway.tensor import TensorBackend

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

    async def observe(batcher, items, deadline):
        if len(items) == 1:
            queued.set()
        return await submit(batcher, items, deadline)

    monkeypatch.setattr(TensorBackend, "_predict", hold)
    monkeypatch.setattr(DynamicBatcher, "submit", observe)

    async def exercise():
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

    asyncio.run(asyncio.wait_for(exercise(), timeout=35))


def test_breaker_isolates_a_failed_version(
    targets: tuple[str, str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from inference_gateway.tensor import TensorBackend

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
