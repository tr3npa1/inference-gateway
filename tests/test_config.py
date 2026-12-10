import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from inference_gateway.main import create_app


def test_docs_setting_takes_effect_when_app_is_created(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GATEWAY_DOCS_ENABLED", raising=False)
    with TestClient(create_app()) as client:
        assert client.get("/openapi.json").status_code == 200

    monkeypatch.setenv("GATEWAY_DOCS_ENABLED", "false")
    with TestClient(create_app()) as client:
        for path in ("/openapi.json", "/docs", "/redoc"):
            assert client.get(path).status_code == 404
        assert client.get("/health/ready").status_code == 200


def test_invalid_docs_setting_prevents_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GATEWAY_DOCS_ENABLED", "sometimes")
    with pytest.raises(ValidationError, match="GATEWAY_DOCS_ENABLED"):
        create_app()
