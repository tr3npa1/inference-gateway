from uuid import UUID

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
