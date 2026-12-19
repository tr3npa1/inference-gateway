import asyncio
import json
from uuid import UUID

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from api.main import create_app
from serving.tensor import BackendCapabilities, BackendKind


def test_docs_setting_takes_effect_when_app_is_created(monkeypatch):
    monkeypatch.delenv("GATEWAY_DOCS_ENABLED", raising=False)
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


def test_prediction_errors_are_correlated_and_safe(monkeypatch):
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


def test_real_models_match_reference_and_each_other(manifest, monkeypatch):
    monkeypatch.setenv("GATEWAY_MODEL_MANIFEST", str(manifest))
    rows = [[i + 0.25, 0.5, -i, 0.75] for i in range(10)]
    expected = [[i + 1.25, -i - 0.75] for i in range(10)]
    parity = []
    with TestClient(create_app()) as client:
        assert client.get("/health/ready").status_code == 200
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
