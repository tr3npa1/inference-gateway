import hashlib
import json
import os
from os import getenv
from pathlib import Path
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from api.main import create_app
from serving.cache import PredictionCache


@pytest.fixture(autouse=True)
def local_access(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never inherit a developer's real key policy during tests."""
    for key in tuple(os.environ):
        if key.startswith("GATEWAY_") and not key.startswith("GATEWAY_TEST_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("GATEWAY_ALLOW_ANONYMOUS", "true")


@pytest.fixture
def request_logs(monkeypatch):
    entries = []
    monkeypatch.setattr(
        "monitoring.tracing.logger.info", lambda line: entries.append(json.loads(line))
    )
    return entries


@pytest.fixture
def memory_cache() -> PredictionCache:
    """Share completed writes between requests without requiring a Redis server."""
    saved = {}
    client = Mock()
    client.mget = AsyncMock(side_effect=lambda keys: [saved.get(key) for key in keys])
    client.set = AsyncMock(side_effect=lambda key, value, ex: saved.update({key: value}))

    def pipeline(*, transaction):
        writes = {}
        pipe = Mock()
        pipe.set.side_effect = lambda key, value, ex: writes.update({key: value})
        pipe.execute = AsyncMock(side_effect=lambda: saved.update(writes))
        return pipe

    client.pipeline.side_effect = pipeline
    return PredictionCache(client, "test")


@pytest.fixture(scope="session")
def manifest(tmp_path_factory: pytest.TempPathFactory) -> Path:
    for module in ("numpy", "onnx", "onnxruntime", "torch"):
        pytest.importorskip(module)
    directory = tmp_path_factory.mktemp("affine")
    from load_tests.prepare_tensor_fixture import prepare

    prepare(directory)
    return directory / "models.json"


@pytest.fixture
def cached_manifest(manifest: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    spec = json.loads(manifest.read_text())["affine"]
    spec["artifact"] = str(manifest.parent / spec["artifact"])
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"affine": spec | {"cache_ttl_seconds": 2}, "uncached": spec}))
    monkeypatch.setenv("GATEWAY_MODEL_MANIFEST", str(path))
    return path


@pytest.fixture
def fallback_manifest(manifest: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    specs = json.loads(manifest.read_text())
    for spec in specs.values():
        spec["artifact"] = str(manifest.parent / spec["artifact"])
        spec.update(failure_threshold=1, cache_ttl_seconds=60)
    primary = specs["affine"]
    primary["fallback"] = specs["affine-torch"] | {"version": "2", "max_batch_size": 2}
    path = tmp_path / "fallback.json"
    path.write_text(json.dumps({"affine": primary}))
    monkeypatch.setenv("GATEWAY_MODEL_MANIFEST", str(path))
    return path


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def pg_model(monkeypatch):
    url = getenv("GATEWAY_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set GATEWAY_TEST_DATABASE_URL to a migrated test database")
    monkeypatch.setenv("GATEWAY_DATABASE_URL", url)
    name = f"test-{uuid4().hex}.model"
    engine = create_engine(url)
    try:
        yield name
    finally:
        with engine.begin() as conn:
            params = {"n": name}
            conn.execute(
                text("""
                UPDATE registry_models SET canary=NULL, canary_samples='[]'::jsonb,
                    active_version=NULL, fallback_version=NULL WHERE name=:n
            """),
                params,
            )
            conn.execute(text("DELETE FROM registry_versions WHERE model=:n"), params)
            conn.execute(text("DELETE FROM registry_models WHERE name=:n"), params)
        engine.dispose()


@pytest.fixture
def register(pg_model, manifest, monkeypatch):
    """Create two real versions, plus any additional versions needed by this case."""
    monkeypatch.setenv("GATEWAY_ARTIFACT_ROOT", str(manifest.parent))
    specs = json.loads(manifest.read_text())
    base = f"/v1/models/{pg_model}"

    def seed(*, extra=None, active=None, **settings):
        versions = {"1": {}, "2": {}, **(extra or {})}
        with TestClient(create_app()) as client:
            assert client.post("/v1/models", json={"name": pg_model}).status_code == 201
            for version, changes in versions.items():
                spec = specs["affine-torch" if version == "2" else "affine"] | settings | changes
                data = (manifest.parent / spec["artifact"]).read_bytes()
                spec.update(version=version, sha256=hashlib.sha256(data).hexdigest())
                assert client.post(base + "/versions", json=spec).status_code == 201
            if active:
                initial = {"active_version": active, "expected_revision": 0}
                assert client.put(base + "/deployment", json=initial).status_code == 200
        return base

    return seed
