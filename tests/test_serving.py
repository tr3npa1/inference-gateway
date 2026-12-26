import asyncio
import json
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from api.main import create_app
from inference_gateway.main import create_app as legacy_app
from monitoring.metrics import Histogram
from serving.batcher import BackendBusy
from serving.llm_backend import ChatRequest
from serving.tensor import BackendCapabilities, BackendKind

CHAT = "/v1/models/local-chat/chat"
PROMPT = {"messages": [{"role": "user", "content": "private input"}], "max_tokens": 16}
ANSWER = {"role": "assistant", "content": "private answer"}


@pytest.fixture
def upstream(monkeypatch):
    server = AsyncMock(
        return_value=httpx.Response(
            200,
            json={"choices": [{"message": ANSWER, "finish_reason": "stop"}]},
            headers={"Set-Cookie": "session=private"},
        )
    )
    monkeypatch.setenv("GATEWAY_LLM_MODEL", "org/private-model")
    monkeypatch.setattr(
        "api.main.AsyncClient",
        lambda **options: httpx.AsyncClient(transport=httpx.MockTransport(server), **options),
    )
    return server


def test_chat_uses_only_configured_server_and_isolates_conversations(upstream, request_logs):
    with TestClient(create_app()) as client:
        backend = client.app.state.llm
        for _ in range(2):
            response = client.post(CHAT, json=PROMPT, headers={"Authorization": "Bearer private"})
            assert response.json() == {
                "model": "local-chat",
                "request_id": response.headers["X-Request-ID"],
                "backend": "local-llm",
                "content": "private answer",
                "finish_reason": "stop",
            }
            assert "X-Cache" not in response.headers
        assert upstream.await_count == 2
        [sent] = upstream.await_args.args
        assert str(sent.url) == "http://127.0.0.1:11434/v1/chat/completions"
        assert not {"authorization", "cookie"} & set(sent.headers)
        assert json.loads(sent.content) == {**PROMPT, "model": "org/private-model", "stream": False}
        assert [s["name"] for s in request_logs[0]["steps"]] == ["admit", "select", "execute"]
        metrics = client.get("/metrics").text
        assert 'gateway_executions_total{backend="local-llm",outcome="success"} 2' in metrics
        assert 'gateway_prediction_requests_total{operation="chat",status="200"} 2' in metrics
        assert "gateway_batch_size_rows_count 0" in metrics
        assert "private" not in metrics + json.dumps(request_logs)
    assert backend.client.is_closed and client.app.state.llm is None


def test_chat_is_opt_in_and_rejects_overrides(upstream, monkeypatch):
    with TestClient(create_app()) as client:
        assert client.post("/v1/models/other/chat", json=PROMPT).status_code == 404
        for change in (
            {"messages": []},
            {"messages": [{"role": "user", "content": " "}]},
            {"max_tokens": True},
            {"max_tokens": 1025},
            {"model": "other"},
            {"stream": True},
        ):
            assert client.post(CHAT, json={**PROMPT, **change}).status_code == 422
    monkeypatch.delenv("GATEWAY_LLM_MODEL")
    with TestClient(create_app()) as client:
        assert client.post(CHAT, json=PROMPT).status_code == 404
    upstream.assert_not_awaited()


def test_chat_failure_cooldown_and_recovery(upstream, request_logs):
    upstream.side_effect = [
        httpx.ConnectError("private"),
        httpx.Response(500, text="private"),
        httpx.Response(
            200, json={"choices": [{"message": PROMPT["messages"][0], "finish_reason": "stop"}]}
        ),
        upstream.return_value,
    ]
    with TestClient(create_app()) as client:
        for _ in range(3):
            reply = client.post(CHAT, json=PROMPT)
            assert reply.status_code == 502 and reply.json()["code"] == "backend_failure"
            assert "private" not in reply.text
        blocked = client.post(CHAT, json=PROMPT)
        assert blocked.status_code == 503 and "Retry-After" in blocked.headers
        assert "private" not in json.dumps(request_logs)
        assert upstream.await_count == 3
        client.app.state.llm.breaker.retry_at = 0
        assert client.post(CHAT, json=PROMPT).status_code == 200
        assert client.app.state.llm.breaker.state == "closed"


@pytest.mark.parametrize(
    "limit,code", [("LLM_TIMEOUT", "execution_timeout"), ("TIMEOUT", "deadline_exceeded")]
)
def test_chat_timeouts_release_the_slot(upstream, monkeypatch, limit, code):
    async def hang(request):
        await asyncio.Event().wait()

    upstream.side_effect = hang
    monkeypatch.setenv(f"GATEWAY_{limit}_SECONDS", "0.1")
    with TestClient(create_app()) as client:
        reply = client.post(CHAT, json=PROMPT)
        assert reply.status_code == 504 and reply.json()["code"] == code
        assert client.app.state.llm.breaker.failures == (code == "execution_timeout")
        upstream.side_effect = None
        assert client.post(CHAT, json=PROMPT).status_code == 200


def test_late_chat_success_cannot_close_a_recovery_probe(upstream, monkeypatch, request_logs):
    async def late_reply(request):
        # Advance the model clock without yielding to the scheduled timeout callback.
        loop = asyncio.get_running_loop()
        clock = loop.time
        monkeypatch.setattr(loop, "time", lambda: clock() + 2)
        return upstream.return_value

    monkeypatch.setenv("GATEWAY_LLM_TIMEOUT_SECONDS", "1")
    upstream.side_effect = late_reply
    with TestClient(create_app()) as client:
        backend = client.app.state.llm
        backend.breaker.state = "open"
        reply = client.post(CHAT, json=PROMPT)
        assert reply.status_code == 504 and reply.json()["code"] == "execution_timeout"
        assert backend.breaker.state == "open" and not backend.busy
        assert backend.metrics.executions["local-llm", "timeout"] == 1
        assert request_logs[0]["steps"][-1]["failed"]
        assert client.post(CHAT, json=PROMPT).status_code == 503
        upstream.assert_awaited_once()


@pytest.mark.anyio
async def test_chat_busy_and_cancelled_recovery_probe(upstream):
    started = asyncio.Event()

    async def hang(request):
        started.set()
        await asyncio.Event().wait()

    upstream.side_effect = hang
    app = create_app()
    async with app.router.lifespan_context(app), asyncio.timeout(3):
        backend = app.state.llm
        backend.breaker.state = "open"
        body = ChatRequest(**PROMPT)
        active = asyncio.create_task(backend.complete(body))
        await started.wait()
        with pytest.raises(BackendBusy):
            await backend.complete(body)
        active.cancel()
        with pytest.raises(asyncio.CancelledError):
            await active
        upstream.side_effect = None
        assert (await backend.complete(body)).content == ANSWER["content"]


def test_histogram_buckets_include_exact_limits_and_overflow():
    histogram = Histogram((1, 2))
    for value in (0.5, 1, 1.5, 2, 5):
        histogram.observe(value)
    assert list(histogram.lines("latency", "Elapsed time.")) == [
        "# HELP latency Elapsed time.",
        "# TYPE latency histogram",
        'latency_bucket{le="1"} 2',
        'latency_bucket{le="2"} 4',
        'latency_bucket{le="+Inf"} 5',
        "latency_count 5",
        "latency_sum 10.0",
    ]


def test_docs_setting_takes_effect_when_app_is_created(monkeypatch):
    with TestClient(create_app()) as client:
        assert client.get("/openapi.json").status_code == 200

    monkeypatch.setenv("GATEWAY_DOCS_ENABLED", "false")
    with TestClient(create_app()) as client:
        for path in ("/openapi.json", "/docs", "/redoc"):
            assert client.get(path).status_code == 404
        assert client.get("/health/ready").status_code == 200


def test_invalid_docs_setting_prevents_startup(monkeypatch):
    monkeypatch.setenv("GATEWAY_DOCS_ENABLED", "sometimes")
    with pytest.raises(ValidationError, match="GATEWAY_DOCS_ENABLED"):
        create_app()


def test_liveness_does_not_require_startup():
    client = TestClient(create_app())
    try:
        response = client.get("/health/live")
        assert response.status_code == 200
        assert response.json() == {"status": "alive"}
    finally:
        client.close()


def test_readiness_follows_the_application_lifespan():
    app = create_app()
    probe = TestClient(app)
    try:
        before = probe.get("/health/ready")
        assert before.status_code == 503
        assert before.json() == {"status": "unavailable"}

        with TestClient(app) as running:
            ready = running.get("/health/ready")
            assert ready.status_code == 200
            assert ready.json() == {"status": "ready"}
            assert ready.headers["cache-control"] == "no-store"

        after = probe.get("/health/ready")
        assert after.status_code == 503
        assert after.json() == {"status": "unavailable"}
    finally:
        probe.close()


def test_failed_startup_detaches_resources_and_allows_retry(cached_manifest, monkeypatch):
    monkeypatch.setenv("GATEWAY_REDIS_URL", "redis://localhost")
    monkeypatch.setenv("GATEWAY_LLM_MODEL", "local")
    redis = AsyncMock()
    monkeypatch.setattr("api.main.Redis.from_url", Mock(return_value=redis))
    app = create_app()
    with monkeypatch.context() as startup:
        startup.setattr("api.main.AsyncClient", Mock(side_effect=RuntimeError("chat setup")))
        with pytest.raises(RuntimeError, match="chat setup"), TestClient(app):
            pass
    redis.aclose.assert_awaited_once()
    assert not app.state.ready and not app.state.deployments
    assert app.state.redis is app.state.cache is app.state.llm is None
    with TestClient(app) as client:
        assert client.get("/health/ready").status_code == 200
        retry = client.post("/v1/models/uncached/predict", json={"input": [1, 2, 3, 4]})
        assert retry.json()["output"] == [5, -1]
    assert redis.aclose.await_count == 2


def test_prediction_errors_are_correlated_and_safe(request_logs):
    with TestClient(create_app()) as client:
        url = "/v1/models/missing/predict"
        invalid = client.post(url, json={"input": ["private-payload"]})
        unknown = client.post(url, json={"input": [1.0]})
        empty_batch = client.post(url + "-batch", json={"inputs": []})
    for response, status, code in (
        (invalid, 422, "invalid_request"),
        (unknown, 404, "model_not_found"),
        (empty_batch, 422, "invalid_request"),
    ):
        assert response.status_code == status
        assert response.json()["code"] == code
        assert str(UUID(response.headers["X-Request-ID"])) == response.json()["request_id"]
    assert invalid.headers["X-Request-ID"] != unknown.headers["X-Request-ID"]
    assert "private-payload" not in invalid.text
    assert "private-payload" not in json.dumps(request_logs)
    assert [item["error"] for item in request_logs] == [
        "invalid_request",
        "model_not_found",
        "invalid_request",
    ]
    assert request_logs[1]["steps"][-1]["failed"]


def test_trace_continues_parent_without_trusting_request_identity(request_logs):
    parent = "c7" * 16
    header = f"00-{parent}-0123456789abcdef-01"
    with TestClient(create_app()) as client:
        first = client.get(
            "/health/live?key=private",
            headers={
                "traceparent": header,
                "X-Request-ID": "private",
                "Authorization": "Bearer private",
            },
        )
        bad = client.get("/private", headers={"traceparent": "private"})
        duplicate = client.get("/health/live", headers=[("traceparent", header)] * 2)
    assert first.headers["X-Trace-ID"] == parent
    assert len(request_logs) == 3
    assert "private" not in json.dumps(request_logs)
    for response, entry in zip((first, bad, duplicate), request_logs, strict=True):
        assert entry["request_id"] == response.headers["X-Request-ID"]
        assert entry["trace_id"] == response.headers["X-Trace-ID"]
        assert len(entry["trace_id"]) == 32 and int(entry["trace_id"], 16)
        assert entry["duration_ms"] >= 0 and entry["status"] == response.status_code
    assert len({entry["trace_id"] for entry in request_logs}) == 3


def test_unexpected_failure_returns_logged_ids_without_exception_text(request_logs):
    app = create_app()

    @app.get("/broken")
    async def broken():
        raise RuntimeError("sensitive detail")

    with TestClient(app, raise_server_exceptions=False) as client:
        reply = client.get("/broken")
    [entry] = request_logs
    assert entry["status"] == reply.status_code == 500
    assert entry["error"] == reply.json()["code"] == "internal_error"
    assert entry["request_id"] == reply.json()["request_id"]
    assert entry["trace_id"] == reply.headers["X-Trace-ID"]
    assert "sensitive detail" not in json.dumps(entry)


@pytest.mark.anyio
async def test_prediction_deadline_includes_reading_the_body(monkeypatch):
    monkeypatch.setenv("GATEWAY_TIMEOUT_SECONDS", "0.1")
    app = create_app()

    async def slow_body():
        yield b'{"inputs":['
        await asyncio.Event().wait()

    async with asyncio.timeout(3):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            reply = await client.post(
                "/v1/models/slow/predict-batch",
                headers={"Content-Type": "application/json"},
                content=slow_body(),
            )
            assert reply.status_code == 504
            assert reply.json()["code"] == "deadline_exceeded"
            assert reply.json()["request_id"] == reply.headers["X-Request-ID"]


def deployment(backend: BackendKind, batch_limit: int | None) -> BackendCapabilities:
    return BackendCapabilities(
        backend=backend,
        runtime=backend.value,
        device="cpu",
        precision="fp32",
        input_contract="input-v1",
        output_contract="output-v1",
        max_concurrent_executions=3,
        max_tensor_batch_size=batch_limit,
    )


@pytest.mark.parametrize(
    ("backend", "batch_limit", "can_batch"),
    [
        (BackendKind.ONNX, 1, False),
        (BackendKind.PYTORCH, 2, True),
        (BackendKind.LOCAL_LLM, None, False),
    ],
)
def test_dynamic_batching_eligibility(backend, batch_limit, can_batch):
    assert deployment(backend, batch_limit).supports_dynamic_batching is can_batch


@pytest.mark.parametrize("backend", [BackendKind.ONNX, BackendKind.PYTORCH])
def test_tensor_backend_requires_batch_limit(backend):
    with pytest.raises(ValidationError, match="requires a tensor batch size limit"):
        deployment(backend, None)


def test_chat_backend_rejects_tensor_batch_limit():
    with pytest.raises(ValidationError, match="individual conversations"):
        deployment(BackendKind.LOCAL_LLM, 1)


def test_legacy_client_batch_boundaries_with_chat_enabled(cached_manifest, upstream):
    url = "/v1/models/uncached/predict-batch"
    rows = [[i, 0, 1, 2] for i in range(64)]
    with TestClient(legacy_app()) as client:
        reply = client.post(url, json={"version": "1", "inputs": rows})
        assert reply.status_code == 200
        body = reply.json()
        assert body["request_id"] == reply.headers["X-Request-ID"]
        assert [item["output"] for item in body["results"]] == [[i, -1] for i in range(64)]
        assert all(item["execution"]["version"] == "1" for item in body["results"])
        invalid = client.post(url, json={"inputs": [[1], [2]]})
        assert invalid.status_code == 200
        errors = [item["error"]["code"] for item in invalid.json()["results"]]
        assert errors == ["invalid_shape"] * 2
        over = client.post(url, json={"inputs": [*rows, rows[0]]})
        assert over.status_code == 422 and over.json()["code"] == "invalid_request"
        assert client.app.state.metrics.executions == {("onnx", "success"): 8}
        upstream.assert_not_awaited()


def test_real_models_match_reference_and_each_other(manifest, monkeypatch):
    monkeypatch.setenv("GATEWAY_MODEL_MANIFEST", str(manifest))
    rows = [[i + 0.25, 0.5, -i, 0.75] for i in range(10)]
    expected = [[i + 1.25, -i - 0.75] for i in range(10)]
    parity = []
    with TestClient(create_app()) as client:
        assert client.get("/health/ready").status_code == 200
        classified = client.post(
            "/v1/models/classifier/predict-batch",
            json={"inputs": [[1, 2, 3, 4], [0, 1, 5, 0], [1, 0, 1, 0]]},
        )
        assert [r["output"] for r in classified.json()["results"]] == [[0], [1], [0]]
        assert float(classified.headers["Server-Timing"].removeprefix("gateway;dur=")) >= 0
        for name, kind in (("affine", "onnx"), ("affine-torch", "pytorch")):
            url = f"/v1/models/{name}/predict"
            single = client.post(url, json={"input": rows[0], "version": "1"})
            assert single.status_code == 200
            assert single.json()["output"] == expected[0]
            identity = single.json()["execution"]
            assert identity["model"] == name and identity["backend"] == kind
            assert identity["version"] == "1" and identity["fallback_used"] is False

            batch = client.post(url + "-batch", json={"inputs": [*rows[:2], [0], *rows[2:]]})
            assert batch.status_code == 200
            results = batch.json()["results"]
            assert len(results) == len(rows) + 1
            assert results.pop(2)["error"]["code"] == "invalid_shape"
            assert all(item["execution"] == identity for item in results)
            outputs = [item["output"] for item in results]
            assert outputs == expected
            parity.append(outputs)

            invalid = client.post(url, json={"input": [1]})
            assert invalid.status_code == 422 and invalid.json()["code"] == "invalid_shape"
            pinned = client.post(url, json={"input": rows[0], "version": "missing"})
            assert pinned.status_code == 404 and pinned.json()["code"] == "version_not_found"
    assert parity[0] == parity[1]


@pytest.mark.parametrize("model", ["affine", "affine-torch"])
def test_incompatible_artifact_blocks_startup(model, manifest, tmp_path, monkeypatch):
    spec = json.loads(manifest.read_text())[model]
    spec["artifact"] = str(manifest.parent / spec["artifact"])
    spec["output_shape"] = [3]
    broken = tmp_path / "models.json"
    broken.write_text(json.dumps({model: spec}))
    monkeypatch.setenv("GATEWAY_MODEL_MANIFEST", str(broken))
    app = create_app()
    with pytest.raises(ValueError), TestClient(app):
        pass
    assert app.state.ready is False
