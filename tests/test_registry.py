import hashlib
from os import getenv
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from inference_gateway.main import create_app


def test_registry_disabled_preserves_health(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GATEWAY_DATABASE_URL", raising=False)
    monkeypatch.delenv("GATEWAY_MODEL_MANIFEST", raising=False)
    with TestClient(create_app()) as client:
        assert client.get("/health/ready").status_code == 200
        result = client.get("/v1/models")
        assert result.status_code == 503
        assert result.json()["code"] == "registry_unavailable"


def test_postgres_version_registration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    url = getenv("GATEWAY_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set GATEWAY_TEST_DATABASE_URL to a migrated test database")
    monkeypatch.setenv("GATEWAY_DATABASE_URL", url)
    monkeypatch.setenv("GATEWAY_ARTIFACT_ROOT", str(tmp_path))
    monkeypatch.delenv("GATEWAY_MODEL_MANIFEST", raising=False)
    prefix = f"test-{uuid4().hex}"
    name = f"{prefix}.model"
    models = "/v1/models"
    versions = f"{models}/{name}/versions"
    artifact = tmp_path / "weights.onnx"
    data = b"registry-test-artifact"
    artifact.write_bytes(data)
    body = {
        "version": "1",
        "backend": "onnx",
        "artifact": artifact.name,
        "input_contract": "features",
        "output_contract": "score",
        "input_shape": [4],
        "output_shape": [1],
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    engine = create_engine(url)
    try:
        with TestClient(create_app()) as client:
            assert client.post(versions, json=body).status_code == 404
            assert client.post(models, json={"name": name}).status_code == 201
            assert client.post(models, json={"name": name}).status_code == 409
            assert client.get(models, params={"after": prefix, "limit": 1}).json() == [name]
            for invalid in ({"sha256": "0" * 64}, {"artifact": "../outside.onnx"}):
                assert client.post(versions, json=body | invalid).status_code == 422
            assert client.get(versions).json() == []
            created = client.post(versions, json=body)
            assert created.status_code == 201
            saved = created.json()
            assert saved["size_bytes"] == len(data)
            assert client.post(versions, json=body | {"device": "cuda:0"}).status_code == 409
        with TestClient(create_app()) as restarted:
            assert restarted.get(versions).json() == ["1"]
            assert restarted.get(f"{versions}/1").json() == saved
            response = restarted.post(f"{models}/{name}/predict", json={"input": [1, 2, 3, 4]})
            assert response.status_code == 409
            assert response.json()["code"] == "no_active_version"
            artifact.write_bytes(b"changed after registration")
            change = {"active_version": "1", "expected_revision": 0}
            rejected = restarted.put(f"{models}/{name}/deployment", json=change)
            assert rejected.status_code == 422 and rejected.json()["code"] == "invalid_artifact"
            assert restarted.get(f"{models}/{name}/deployment").json()["revision"] == 0
    finally:
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM registry_versions WHERE model = :n"), {"n": name})
            conn.execute(text("DELETE FROM registry_models WHERE name = :n"), {"n": name})
        engine.dispose()
