import asyncio
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event, current_thread
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import TimeoutError as PoolTimeout

from api.main import create_app
from api.router import RegistryRouting
from monitoring.metrics import Metrics


@pytest.mark.anyio
async def test_shared_snapshot_keeps_individual_canary_choices_and_expires():
    routing = RegistryRouting(Mock(), None, {"metrics": Metrics()})
    routing.loaded = {("m", "1"): "stable", ("m", "2"): "trial"}
    row = dict(
        version="1",
        candidate="2",
        percent="20",
        revision=7,
        fallback_version="3",
        trial_spec={},
        trial_sha="abc",
    )
    routing.find = Mock(side_effect=[row, dict(row, version="2", candidate=None)])
    trial, stable = await asyncio.gather(
        routing.lookup(None, "m", None, "00000000"),
        routing.lookup(None, "m", None, "ffffffff"),
    )
    routing.find.assert_called_once_with("m", None)
    assert (trial.primary, trial.canary_revision, trial.fallback) == ("trial", 7, "3")
    assert (stable.primary, stable.canary_revision) == ("stable", None)
    promoted = await routing.lookup(None, "m", None, "ffffffff")
    assert (promoted.primary, promoted.canary_revision) == ("trial", None)


def test_registry_disabled_preserves_health():
    with TestClient(create_app()) as client:
        assert client.get("/health/ready").status_code == 200
        result = client.get("/v1/models")
        assert result.status_code == 503
        assert result.json()["code"] == "registry_unavailable"


def test_registry_pool_exhaustion_cannot_silently_select_a_local_model(cached_manifest):
    with TestClient(create_app(), raise_server_exceptions=False) as client:
        routing = client.app.state.routing = RegistryRouting(
            Mock(), None, {"metrics": client.app.state.metrics}
        )
        routing.find = Mock(side_effect=[PoolTimeout("private pool details"), None])
        url = "/v1/models/affine/predict"
        body = {"input": [1, 2, 3, 4]}
        busy = client.post(url, json=body)
        assert busy.status_code == 503 and busy.json()["code"] == "registry_unavailable"
        assert "private" not in busy.text
        assert not client.app.state.metrics.executions
        assert client.post(url, json=body).json()["output"] == [5, -1]


def test_lookup_and_inference_use_separate_workers(cached_manifest, monkeypatch):
    monkeypatch.setenv("GATEWAY_DATABASE_URL", "unused")
    monkeypatch.setattr("api.main.open_registry", lambda url, resources: None)
    app = create_app()
    threads = []

    def find(model, version):
        threads.append(current_thread())
        return None

    with TestClient(app) as client:
        backend = app.state.deployments["uncached"].primary
        predict = backend._predict

        def run(items):
            threads.append(current_thread())
            return predict(items)

        monkeypatch.setattr(app.state.routing, "find", find)
        monkeypatch.setattr(backend, "_predict", run)
        reply = client.post("/v1/models/uncached/predict", json={"input": [1, 2, 3, 4]})
        assert reply.json()["output"] == [5, -1]
    lookup, model = threads
    assert lookup is not model and not lookup.is_alive()


def test_postgres_version_registration(pg_model, tmp_path, monkeypatch):
    monkeypatch.setenv("GATEWAY_ARTIFACT_ROOT", str(tmp_path))
    name = pg_model
    prefix = name.removesuffix(".model")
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


def test_compare_archive_and_restore_versions(register):
    base = register(active="1")
    versions = base + "/versions"
    with TestClient(create_app()) as client:
        diff = client.get(versions + "/1/compare/2").json()
        assert diff["backend"] == ["onnx", "pytorch"] and "input_shape" not in diff
        change = {"archived": True, "expected_revision": 1}
        assert client.put(versions + "/1/archive", json=change).status_code == 409
        path = versions + "/2/archive"
        assert client.put(path, json=change).json()["revision"] == 2
        assert client.put(path, json=change).status_code == 409
        assert client.get(versions).json() == ["1"]
        assert client.get(versions + "?archived=true").json() == ["2"]
        assert client.get(versions + "/2").json()["version"] == "2"
        pin = {"version": "2", "input": [1, 2, 3, 4]}
        assert client.post(base + "/predict", json=pin).status_code == 404
        activate = {"active_version": "2", "expected_revision": 2}
        assert client.put(base + "/deployment", json=activate).status_code == 404
        restore = {"archived": False, "expected_revision": 2}
        assert client.put(path, json=restore).json()["revision"] == 3
        assert client.post(base + "/predict", json=pin).json()["output"] == [5, -1]


def test_registered_version_routing(
    register, pg_model, manifest, tmp_path, monkeypatch, memory_cache
):
    name = pg_model
    base = f"/v1/models/{name}"
    deployment = base + "/deployment"
    specs = json.loads(manifest.read_text())
    legacy = specs["affine"] | {"artifact": str(manifest.parent / "affine.onnx")}
    shadow = tmp_path / "models.json"
    shadow.write_text(json.dumps({name: legacy}))
    monkeypatch.setenv("GATEWAY_MODEL_MANIFEST", str(shadow))
    register(extra={"bad": {"output_shape": [3]}}, cache_ttl_seconds=60)
    with TestClient(create_app()) as client:
        client.app.state.cache = memory_cache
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


def test_registry_fallback_is_revision_checked_and_stable_in_flight(
    register, pg_model, monkeypatch
):
    name = pg_model
    base = register(extra={"3": {"output_contract": "different-meaning"}}, failure_threshold=1)
    deployment = base + "/deployment"
    started, release = Event(), Event()

    def fail(rows):
        started.set()
        assert release.wait(15)
        raise ValueError("injected failure")

    with TestClient(create_app()) as admin:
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
            archive = base + "/versions/2/archive"
            change = {"archived": True, "expected_revision": 2}
            assert client.put(archive, json=change).json()["revision"] == 3
        finally:
            release.set()
        result = pending.result(timeout=15).json()
        assert result["output"] == [5, -1] and result["execution"]["fallback_used"]
        assert result["execution"]["version"] == "2"
        assert client.post(base + "/predict", json=body).json()["code"] == "circuit_open"
        restore = {"archived": False, "expected_revision": 3}
        assert client.put(archive, json=restore).json()["revision"] == 4
        assert client.put(deployment, json=pair | {"expected_revision": 4}).status_code == 200
        pin = client.post(base + "/predict", json=body | {"version": "1"})
        assert pin.status_code == 503 and pin.json()["code"] == "circuit_open"
        batch = client.post(base + "/predict-batch", json={"inputs": [body["input"]] * 2})
        assert all(row["execution"]["fallback_used"] for row in batch.json()["results"])
