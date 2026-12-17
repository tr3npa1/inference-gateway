"""One authorized retry under the original HTTP request budget."""

import asyncio
import json
from itertools import islice
from pathlib import Path
from threading import Event
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from inference_gateway.cache import PredictionCache
from inference_gateway.main import create_app
from inference_gateway.serving import BackendBusy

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
def test_unsafe_manifest_fails_before_ready(fallback_manifest: Path, change: dict) -> None:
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
def test_spare_is_rechecked_before_dispatch(
    fallback_manifest: Path, attribute: str, change: dict
) -> None:
    with TestClient(create_app()) as client:
        primary = client.app.state.deployments["affine"]
        spare = client.app.state.fallbacks["affine"]
        primary._predict = Mock(side_effect=ValueError)
        # Same element counts are insufficient if a loaded adapter's interface differs.
        setattr(spare, attribute, getattr(spare, attribute).model_copy(update=change))
        spare.infer = AsyncMock()
        response = client.post(URL, json={"input": ROW})
        assert response.status_code == 503 and response.json()["code"] == "fallback_unavailable"
        spare.infer.assert_not_awaited()


def test_fallback_preserves_pins_cache_and_recovery(
    fallback_manifest: Path, memory_cache: PredictionCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(create_app()) as client:
        client.app.state.cache = memory_cache
        primary = client.app.state.deployments["affine"]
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


def test_late_chunk_failure_replays_valid_rows_on_one_spare(
    fallback_manifest: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(create_app()) as client:
        primary = client.app.state.deployments["affine"]
        spare = client.app.state.fallbacks["affine"]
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


def test_busy_invalid_and_expired_requests_do_not_switch(
    fallback_manifest: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(create_app()) as client:
        primary = client.app.state.deployments["affine"]
        spare = client.app.state.fallbacks["affine"]
        run = AsyncMock(side_effect=[BackendBusy(), TimeoutError()])
        monkeypatch.setattr(primary, "infer", run)
        other = AsyncMock()
        monkeypatch.setattr(spare, "infer", other)
        assert client.post(URL, json={"input": [1]}).status_code == 422
        assert client.post(URL, json={"version": "9", "input": ROW}).status_code == 404
        assert client.post(URL, json={"input": ROW}).json()["code"] == "backend_busy"
        assert client.post(URL, json={"input": ROW}).json()["code"] == "deadline_exceeded"
        other.assert_not_awaited()


def test_execution_timeout_uses_remaining_budget(
    fallback_manifest: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    specs = json.loads(fallback_manifest.read_text())
    specs["affine"]["execution_timeout_seconds"] = 0.1
    fallback_manifest.write_text(json.dumps(specs))
    release = Event()
    with TestClient(create_app()) as client:
        primary = client.app.state.deployments["affine"]
        spare = client.app.state.fallbacks["affine"]
        monkeypatch.setattr(primary, "_predict", lambda rows: release.wait(5) and [[0, 0]])
        for backend in (primary, spare):
            monkeypatch.setattr(backend, "infer", AsyncMock(wraps=backend.infer))
        try:
            reply = client.post(URL, json={"input": ROW})
            assert reply.json()["execution"]["fallback_used"] and reply.json()["output"] == [5, -1]
            assert primary.infer.await_args.kwargs == spare.infer.await_args.kwargs
            assert primary._pending is not None and primary._breaker.state == "open"
        finally:
            release.set()


def test_two_failures_stop_after_one_retry(
    fallback_manifest: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(create_app()) as client:
        fail = Mock(side_effect=RuntimeError("private runtime failure"))
        monkeypatch.setattr(client.app.state.deployments["affine"], "_predict", fail)
        monkeypatch.setattr(client.app.state.fallbacks["affine"], "_predict", fail)
        for status, code in [(502, "backend_failure"), (503, "circuit_open")]:
            response = client.post(URL, json={"input": ROW})
            assert response.status_code == status and response.json()["code"] == code
            assert response.headers["X-Request-ID"] == response.json()["request_id"]
            assert "private" not in response.text
        assert int(response.headers["Retry-After"]) > 0
        assert fail.call_count == 2


def test_fallback_burst_respects_spare_capacity_and_recovers(
    fallback_manifest: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GATEWAY_QUEUE_BATCHES", "1")
    monkeypatch.setenv("GATEWAY_BATCH_WINDOW_MS", "0")
    app = create_app()
    started, release = Event(), Event()

    async def exercise() -> None:
        async with app.router.lifespan_context(app):
            primary = app.state.deployments["affine"]
            spare = app.state.fallbacks["affine"]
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

    asyncio.run(asyncio.wait_for(exercise(), timeout=25))
