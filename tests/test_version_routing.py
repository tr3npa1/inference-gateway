import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from os import getenv
from pathlib import Path
from threading import Event
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from inference_gateway.cache import PredictionCache
from inference_gateway.main import create_app


def test_registered_version_routing(
    manifest: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, memory_cache: PredictionCache
) -> None:
    url = getenv("GATEWAY_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set GATEWAY_TEST_DATABASE_URL to a migrated test database")
    monkeypatch.setenv("GATEWAY_DATABASE_URL", url)
    monkeypatch.setenv("GATEWAY_ARTIFACT_ROOT", str(manifest.parent))
    name = f"routing-{uuid4().hex}"
    base = f"/v1/models/{name}"
    deployment = base + "/deployment"
    specs = json.loads(manifest.read_text())
    legacy = specs["affine"] | {"artifact": str(manifest.parent / "affine.onnx")}
    shadow = tmp_path / "models.json"
    shadow.write_text(json.dumps({name: legacy}))
    monkeypatch.setenv("GATEWAY_MODEL_MANIFEST", str(shadow))
    engine = create_engine(url)
    try:
        with TestClient(create_app()) as client:
            client.app.state.cache = memory_cache
            assert client.post("/v1/models", json={"name": name}).status_code == 201
            for version, fixture in (("1", "affine"), ("2", "affine-torch"), ("bad", "affine")):
                spec = specs[fixture] | {"version": version, "cache_ttl_seconds": 60}
                artifact = manifest.parent / spec["artifact"]
                spec["sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
                if version == "bad":
                    spec["output_shape"] = [3]
                assert client.post(base + "/versions", json=spec).status_code == 201
            sample = {"input": [1, 2, 3, 4]}
            assert client.post(base + "/predict", json=sample).json()["code"] == "no_active_version"
            initial = {"active_version": "1", "expected_revision": 0}
            with ThreadPoolExecutor(max_workers=2) as pool:
                writes = [pool.submit(client.put, deployment, json=initial) for _ in range(2)]
                assert sorted(w.result().status_code for w in writes) == [200, 409]
            state = {"active_version": "1", "revision": 1}
            assert client.get(deployment).json() == state
            invalid = {"active_version": "bad", "expected_revision": 1}
            assert client.put(deployment, json=invalid).json()["code"] == "invalid_artifact"
            assert client.get(deployment).json() == state
            first = client.post(base + "/predict", json=sample)
            assert first.json()["execution"]["version"] == "1"
            assert first.headers["X-Cache"] == "MISS"
            swap = {"active_version": "2", "expected_revision": 1}
            switched = client.put(deployment, json=swap).json()
            assert switched == {"active_version": "2", "revision": 2}
        with TestClient(create_app()) as client:
            client.app.state.cache = memory_cache
            switched_result = client.post(base + "/predict", json=sample)
            assert switched_result.headers["X-Cache"] == "MISS"
            result = switched_result.json()
            assert result["output"] == [5.0, -1.0]
            assert result["execution"]["backend"] == "pytorch"
            assert result["execution"]["version"] == "2"
            batch = {"version": "1", "inputs": [[1, 2, 3, 4], [0, 0, 0, 0]]}
            pinned_batch = client.post(base + "/predict-batch", json=batch)
            assert pinned_batch.headers["X-Cache"] == "PARTIAL"
            items = pinned_batch.json()["results"]
            assert [i["output"] for i in items] == [[5.0, -1.0], [0.0, 0.0]]
            assert all(i["execution"]["version"] == "1" for i in items)
            assert all(i["execution"]["backend"] == "onnx" for i in items)
            off = {"active_version": None, "expected_revision": 2}
            cleared = client.put(deployment, json=off).json()
            assert cleared == {"active_version": None, "revision": 3}
            assert client.post(base + "/predict", json=sample).status_code == 409
            pinned = client.post(base + "/predict", json=sample | {"version": "2"})
            assert pinned.headers["X-Cache"] == "HIT"
            assert pinned.json()["execution"]["version"] == "2"
            missing = client.post(base + "/predict", json=sample | {"version": "missing"})
            assert missing.status_code == 404 and missing.json()["code"] == "version_not_found"
    finally:
        with engine.begin() as conn:
            conn.execute(
                text("UPDATE registry_models SET active_version = NULL WHERE name = :n"),
                {"n": name},
            )
            conn.execute(text("DELETE FROM registry_versions WHERE model = :n"), {"n": name})
            conn.execute(text("DELETE FROM registry_models WHERE name = :n"), {"n": name})
        engine.dispose()


def test_registry_fallback_is_revision_checked_and_stable_in_flight(
    manifest: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = getenv("GATEWAY_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set GATEWAY_TEST_DATABASE_URL to a migrated test database")
    monkeypatch.setenv("GATEWAY_DATABASE_URL", url)
    monkeypatch.setenv("GATEWAY_ARTIFACT_ROOT", str(manifest.parent))
    monkeypatch.delenv("GATEWAY_MODEL_MANIFEST", raising=False)
    name = f"fallback-{uuid4().hex}"
    base = f"/v1/models/{name}"
    deployment = base + "/deployment"
    specs = json.loads(manifest.read_text())
    engine = create_engine(url)
    started, release = Event(), Event()

    def fail(rows):
        started.set()
        assert release.wait(15)
        raise ValueError("injected failure")

    try:
        with TestClient(create_app()) as admin:
            assert admin.post("/v1/models", json={"name": name}).status_code == 201
            for version, fixture in (("1", "affine"), ("2", "affine-torch"), ("3", "affine")):
                spec = specs[fixture] | {"version": version, "failure_threshold": 1}
                artifact = manifest.parent / spec["artifact"]
                spec["sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
                if version == "3":
                    spec["output_contract"] = "different-meaning"
                assert admin.post(base + "/versions", json=spec).status_code == 201
            pair = {"active_version": "1", "fallback_version": "2"}
            for change, status, code in [
                ({"active_version": None}, 422, "invalid_fallback"),
                ({"fallback_version": "1"}, 422, "invalid_fallback"),
                ({"fallback_version": "3"}, 422, "invalid_fallback"),
                ({"fallback_version": "missing"}, 404, "version_not_found"),
            ]:
                invalid = pair | change | {"expected_revision": 0}
                response = admin.put(deployment, json=invalid)
                assert response.status_code == status and response.json()["code"] == code
            for revision in (0, 1):
                response = admin.put(deployment, json=pair | {"expected_revision": revision})
                assert response.json() == pair | {"revision": 1}
        with TestClient(create_app()) as client, ThreadPoolExecutor(max_workers=1) as pool:
            assert client.get(deployment).json() == pair | {"revision": 1}
            routing = client.app.state.routing
            primary = routing.pinned(name, "1")
            monkeypatch.setattr(primary, "_predict", fail)
            assert (name, "2") not in routing.loaded
            body = {"input": [1, 2, 3, 4]}
            pending = pool.submit(client.post, base + "/predict", json=body)
            try:
                assert started.wait(5)
                clear = {"active_version": "1", "expected_revision": 1}
                assert client.put(deployment, json=clear).json() == {
                    "active_version": "1",
                    "revision": 2,
                }
                stale = client.put(deployment, json=pair | {"expected_revision": 1})
                assert stale.status_code == 409 and stale.json()["code"] == "revision_conflict"
            finally:
                release.set()
            result = pending.result(timeout=15).json()
            assert result["output"] == [5, -1] and result["execution"]["fallback_used"]
            assert result["execution"]["version"] == "2"
            assert client.post(base + "/predict", json=body).json()["code"] == "circuit_open"
            assert client.put(deployment, json=pair | {"expected_revision": 2}).status_code == 200
            pin = client.post(base + "/predict", json=body | {"version": "1"})
            assert pin.status_code == 503 and pin.json()["code"] == "circuit_open"
            batch = client.post(base + "/predict-batch", json={"inputs": [body["input"]] * 2})
            assert all(row["execution"]["fallback_used"] for row in batch.json()["results"])
    finally:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE registry_models SET fallback_version=NULL, active_version=NULL "
                    "WHERE name=:n"
                ),
                {"n": name},
            )
            conn.execute(text("DELETE FROM registry_versions WHERE model = :n"), {"n": name})
            conn.execute(text("DELETE FROM registry_models WHERE name = :n"), {"n": name})
        engine.dispose()
