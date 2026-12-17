import asyncio
import json
import time
from os import getenv
from pathlib import Path
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from inference_gateway.cache import PredictionCache
from inference_gateway.main import create_app

URL = "/v1/models/affine/predict"
ROW = [1, 2, 3, 4]


def test_partial_hits_preserve_positions_and_skip_duplicate_work(
    cached_manifest: Path, memory_cache: PredictionCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app()
    with TestClient(app) as client:
        app.state.cache = memory_cache
        backend = app.state.deployments["affine"]
        run = Mock(wraps=backend._predict)
        monkeypatch.setattr(backend, "_predict", run)
        first = client.post(URL, json={"input": ROW})
        repeat = client.post(URL, json={"input": [1.0, 2, 3, 4], "version": "1"})
        assert first.headers["X-Cache"] == "MISS" and repeat.headers["X-Cache"] == "HIT"
        assert first.json()["request_id"] != repeat.json()["request_id"]
        assert repeat.json()["execution"] == first.json()["execution"]
        other = [4, 0, 1, 0]
        mixed = client.post(URL + "-batch", json={"inputs": [other, [0], ROW, other]})
        assert mixed.headers["X-Cache"] == "PARTIAL"
        results = mixed.json()["results"]
        assert results[1]["error"]["code"] == "invalid_shape"
        assert [r["output"] for r in (results[0], results[2], results[3])] == [
            [4, 1],
            [5, -1],
            [4, 1],
        ]
        assert [call.args[0] for call in run.call_args_list] == [[ROW], [other]]
        uncached = client.post("/v1/models/uncached/predict", json={"input": ROW})
        assert uncached.status_code == 200 and "X-Cache" not in uncached.headers
        assert memory_cache.client.mget.await_count == 3


def test_identity_changes_invalidate_saved_rows(
    cached_manifest: Path, memory_cache: PredictionCache
) -> None:
    import onnx

    specs = json.loads(cached_manifest.read_text())
    spec = specs["affine"]
    path = cached_manifest.parent / "model.onnx"
    path.write_bytes(Path(spec["artifact"]).read_bytes())
    spec["artifact"] = str(path)

    def check(name="affine"):
        cached_manifest.write_text(json.dumps({name: spec}))
        with TestClient(create_app()) as client:
            client.app.state.cache = memory_cache
            return client.post(f"/v1/models/{name}/predict", json={"input": ROW}).headers["X-Cache"]

    assert check() == "MISS"
    assert check() == "HIT"
    assert check("other") == "MISS"
    spec["version"] = "2"
    assert check() == "MISS"
    spec["input_contract"] = "new-features"
    assert check() == "MISS"
    changed = onnx.load(spec["artifact"])
    changed.doc_string = "New artifact with the same input and output dimensions"
    onnx.save(changed, path)
    assert check() == "MISS"
    memory_cache.namespace = "other-environment"
    assert check() == "MISS"


def test_unavailable_cache_and_bad_values_do_not_break_inference(
    cached_manifest: Path, memory_cache: PredictionCache
) -> None:
    async def stalled(keys):
        await asyncio.Event().wait()

    app = create_app()
    with TestClient(app) as client:
        app.state.cache = memory_cache
        memory_cache.client.mget.side_effect = stalled
        response = client.post(URL, json={"input": ROW})
        assert response.headers["X-Cache"] == "BYPASS"
        assert response.json()["output"] == [5, -1]
        memory_cache.client.mget.side_effect = [[bytes(40)]]
        broken = Mock()
        broken.execute = AsyncMock(side_effect=ConnectionError)
        memory_cache.client.pipeline.side_effect = None
        memory_cache.client.pipeline.return_value = broken
        response = client.post(URL, json={"input": ROW})
        assert response.headers["X-Cache"] == "MISS"
        assert response.json()["output"] == [5, -1]
        broken.execute.assert_awaited_once()


def test_failed_batch_does_not_publish_earlier_chunks(
    cached_manifest: Path, memory_cache: PredictionCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app()
    with TestClient(app) as client:
        app.state.cache = memory_cache
        backend = app.state.deployments["affine"]
        rows = [[i, 0, 0, 0] for i in range(backend.spec.max_batch_size + 1)]
        with monkeypatch.context() as patch:
            patch.setattr(
                backend, "_predict", Mock(side_effect=[[[0, 0]] * (len(rows) - 1), ValueError()])
            )
            assert client.post(URL + "-batch", json={"inputs": rows}).status_code == 502
        memory_cache.client.pipeline.assert_not_called()
        assert client.post(URL, json={"input": rows[0]}).headers["X-Cache"] == "MISS"


def test_redis_shares_results_until_expiry(
    cached_manifest: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = getenv("GATEWAY_TEST_REDIS_URL")
    if not url:
        pytest.skip("Set GATEWAY_TEST_REDIS_URL to a test Redis instance")
    monkeypatch.setenv("GATEWAY_REDIS_URL", url)
    monkeypatch.setenv("GATEWAY_CACHE_NAMESPACE", uuid4().hex)
    with TestClient(create_app()) as first, TestClient(create_app()) as second:
        assert first.post(URL, json={"input": ROW}).headers["X-Cache"] == "MISS"
        shared = second.post(URL, json={"input": ROW})
        assert shared.headers["X-Cache"] == "HIT"
        assert shared.json()["output"] == [5, -1]
        time.sleep(2.1)
        assert second.post(URL, json={"input": ROW}).headers["X-Cache"] == "MISS"
