import asyncio
from uuid import UUID

import httpx
import pytest
from fastapi.testclient import TestClient

from inference_gateway.main import create_app


def test_prediction_errors_are_correlated_and_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GATEWAY_MODEL_MANIFEST", raising=False)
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


def test_prediction_deadline_includes_reading_the_body(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GATEWAY_TIMEOUT_SECONDS", "0.1")
    app = create_app()

    async def slow_body():
        yield b'{"inputs":['
        await asyncio.Event().wait()

    async def exercise():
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

    asyncio.run(asyncio.wait_for(exercise(), timeout=3))
