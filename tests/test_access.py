import asyncio
import hashlib
import json
import os
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from redis import Redis
from redis.exceptions import ConnectionError

from api.main import create_app
from monitoring.metrics import Metrics

URL = "/v1/models/affine/predict"
ROW = [1, 2, 3, 4]


@pytest.fixture
def protected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    keys = {name: secrets.token_hex(32) for name in ("admin", "alice", "bob")}
    digests = {name: hashlib.sha256(key.encode()).hexdigest() for name, key in keys.items()}
    policy = {
        "admin_sha256": digests["admin"],
        "tenants": [
            {
                "name": name,
                "key_sha256": digests[name],
                "models": ["affine"],
                "requests_per_minute": 2,
                "rows_per_day": 4,
            }
            for name in ("alice", "bob")
        ],
    }
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    monkeypatch.delenv("GATEWAY_ALLOW_ANONYMOUS")
    monkeypatch.setenv("GATEWAY_ACCESS_FILE", str(path))
    monkeypatch.setenv("GATEWAY_REDIS_URL", "redis://127.0.0.1:6379/0")
    monkeypatch.setenv("GATEWAY_CACHE_NAMESPACE", uuid4().hex)
    monkeypatch.setenv("GATEWAY_LIMIT_NAMESPACE", uuid4().hex)
    return {name: {"Authorization": f"Bearer {key}"} for name, key in keys.items()}


def test_closed_default_and_invalid_policy_never_enable_anonymous_access(protected, monkeypatch):
    path = Path(os.environ["GATEWAY_ACCESS_FILE"])
    data = json.loads(path.read_text())
    data["tenants"][1]["key_sha256"] = data["tenants"][0]["key_sha256"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="GATEWAY_ACCESS_FILE") as error:
        create_app()
    assert data["tenants"][0]["key_sha256"] not in str(error.value)
    monkeypatch.setenv("GATEWAY_ALLOW_ANONYMOUS", "true")
    with pytest.raises(ValueError, match="anonymous"):
        create_app()
    monkeypatch.delenv("GATEWAY_ALLOW_ANONYMOUS")
    monkeypatch.delenv("GATEWAY_REDIS_URL")
    with pytest.raises(ValueError, match="Redis"):
        create_app()
    monkeypatch.delenv("GATEWAY_ACCESS_FILE")
    with TestClient(create_app()) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/v1/models").json()["code"] == "access_unconfigured"
        assert client.get("/metrics").status_code == 503
        assert client.post(URL, json={"input": ROW}).status_code == 503


def test_metrics_are_private_bounded_and_local_to_the_app(protected):
    admin = protected["admin"]
    with TestClient(create_app()) as client:
        assert client.get("/metrics").status_code == 401
        assert client.get("/metrics", headers=protected["alice"]).status_code == 403
        denied = client.post("/v1/models/private-name/predict", json={"input": ROW})
        assert denied.status_code == 401
        scrape = client.get("/metrics", headers=admin)
        assert scrape.status_code == 200 and scrape.headers["cache-control"] == "no-store"
        assert scrape.headers["content-type"].startswith("text/plain; version=0.0.4")

        # Scraping consumes CPU and memory but cannot count as a prediction.
        def counters(response):
            return [s for s in response.text.splitlines() if "gateway_process_" not in s]

        assert "gateway_process_cpu_seconds_total " in scrape.text
        assert counters(scrape) == counters(client.get("/metrics", headers=admin))
        assert (
            'gateway_prediction_requests_total{operation="predict",status="401"} 1\n' in scrape.text
        )
        for secret in (
            "private-name",
            "alice",
            denied.headers["X-Request-ID"],
            admin["Authorization"],
        ):
            assert secret not in scrape.text
    with TestClient(create_app()) as other:
        assert (
            "gateway_prediction_duration_seconds_count 0\n"
            in other.get("/metrics", headers=admin).text
        )


def test_authentication_precedes_payload_and_model_lookup(protected):
    with TestClient(create_app()) as client:
        assert client.get("/health/ready").status_code == 200
        key = protected["alice"]["Authorization"]
        for headers in ({}, {"Authorization": "Bearer wrong"}, [("Authorization", key)] * 2):
            response = client.post(URL, headers=headers, content=b"{")
            assert response.status_code == 401
            assert response.headers["WWW-Authenticate"] == "Bearer"
            assert response.headers["X-Request-ID"] == response.json()["request_id"]
            assert key not in response.text and "wrong" not in response.text
        denied = client.post("/v1/models/private/predict-batch", headers=protected["alice"])
        assert denied.status_code == 403
        assert client.post(URL, headers=protected["admin"]).status_code == 403
        assert client.post(URL, headers=protected["alice"], json={}).status_code == 422


def test_chat_checks_model_permission_and_charges_one_unit(protected, monkeypatch):
    monkeypatch.setenv("GATEWAY_LLM_NAME", "affine")
    monkeypatch.setenv("GATEWAY_LLM_MODEL", "local")
    body = {"messages": [{"role": "user", "content": "one"}, {"role": "user", "content": "two"}]}
    with TestClient(create_app()) as client:
        spend = AsyncMock(return_value=(1, 1000))
        client.app.state.redis.eval = spend
        url = "/v1/models/affine/chat"
        assert client.post(url, content=b"{").status_code == 401
        assert client.post(url, headers=protected["admin"], json=body).status_code == 403
        denied = client.post("/v1/models/other/chat", headers=protected["alice"], json=body)
        assert denied.status_code == 403
        spend.assert_not_awaited()
        reply = client.post(url, headers=protected["alice"], json=body)
        assert reply.status_code == 429 and reply.headers["Retry-After"] == "1"
        assert spend.await_count == 1 and spend.await_args.args[-1] == 1


def test_only_admin_can_reach_registry_and_deployment(protected):
    with TestClient(create_app()) as client:
        catalog = "/v1/models"
        for method, url in [
            ("GET", catalog),
            ("POST", catalog + "/affine/versions"),
            ("PUT", catalog + "/affine/deployment"),
            ("GET", catalog + "/affine/deployment"),
            ("GET", catalog + "/affine/deployment/health"),
            ("POST", catalog + "/affine/deployment/rollback"),
        ]:
            assert client.request(method, url).status_code == 401
            assert client.request(method, url, headers=protected["bob"]).status_code == 403
        # Only the administrator makes it as far as this deliberately disabled database.
        assert (
            client.get(catalog, headers=protected["admin"]).json()["code"] == "registry_unavailable"
        )


def test_batch_is_charged_before_cache_and_denied_if_limits_unavailable(
    protected, cached_manifest, memory_cache
):
    with TestClient(create_app()) as client:
        client.app.state.cache = memory_cache
        spend = AsyncMock(side_effect=[(2, 1001), (1, 1), ConnectionError()])
        client.app.state.redis.eval = spend
        headers = protected["alice"]
        oversized = client.post(URL + "-batch", headers=headers, json={"inputs": [ROW] * 5})
        assert oversized.status_code == 429 and "Retry-After" not in oversized.headers
        spend.assert_not_awaited()
        batch = client.post(URL + "-batch", headers=headers, json={"inputs": [ROW, ROW, [0]]})
        assert batch.status_code == 429 and batch.json()["code"] == "quota_exceeded"
        assert batch.headers["Retry-After"] == "2"
        assert spend.await_args.args[-3:] == (2, 4, 3)
        limited = client.post(URL, headers=headers, json={"input": ROW})
        assert limited.status_code == 429 and limited.json()["code"] == "rate_limited"
        assert limited.headers["Retry-After"] == "1"
        failed = client.post(URL, headers=headers, json={"input": ROW})
        assert failed.status_code == 503 and failed.json()["code"] == "limits_unavailable"
        assert failed.json()["request_id"] == failed.headers["X-Request-ID"]
        memory_cache.client.mget.assert_not_awaited()


def test_same_row_stays_private_even_with_spoofed_tenant_header(
    protected, cached_manifest, memory_cache
):
    with TestClient(create_app()) as client:
        client.app.state.cache = memory_cache
        client.app.state.redis.eval = AsyncMock(return_value=(0, 0))
        for name, expected in [
            ("alice", "MISS"),
            ("bob", "MISS"),
            ("alice", "HIT"),
            ("bob", "HIT"),
        ]:
            headers = protected[name] | {"X-Tenant-ID": "alice"}
            response = client.post(URL, headers=headers, json={"input": ROW})
            assert response.headers["X-Cache"] == expected
            assert response.json()["output"] == [5, -1]


@pytest.mark.anyio
@pytest.mark.parametrize("other,expected", [("alice", [9, 9]), ("bob", [2, 7])])
async def test_only_the_same_tenant_can_share_a_calculation(
    protected, manifest, monkeypatch, request_logs, other, expected
):
    monkeypatch.setenv("GATEWAY_MODEL_MANIFEST", str(manifest))
    monkeypatch.setenv("GATEWAY_BATCH_WINDOW_MS", "100")
    app = create_app()
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        app.state.redis.eval = AsyncMock(return_value=(0, 0))
        # A model that uses its batch total makes any mixed-tenant execution visible.
        backend = app.state.deployments["affine"].primary
        backend._predict = lambda rows: [[sum(r[0] for r in rows), 0]] * len(rows)

        async def predict(user, value):
            headers = protected[user] | {"X-Tenant-ID": "alice"}
            reply = await client.post(URL, headers=headers, json={"input": [value, 0, 0, 0]})
            return reply.json()["output"][0]

        assert await asyncio.gather(predict("alice", 2), predict(other, 7)) == expected
        assert app.state.redis.eval.await_count == 2
        assert all(name not in json.dumps(request_logs) for name in protected)


def test_fallback_charges_once_and_keeps_tenant_scope(protected, fallback_manifest, memory_cache):
    with TestClient(create_app()) as client:
        client.app.state.cache = memory_cache
        spend = AsyncMock(return_value=(0, 0))
        client.app.state.redis.eval = spend
        client.app.state.deployments["affine"].primary._predict = Mock(side_effect=ValueError)
        for index, (user, status) in enumerate(
            [("alice", "MISS"), ("bob", "MISS"), ("alice", "HIT")], start=1
        ):
            reply = client.post(
                URL + "-batch", headers=protected[user], json={"inputs": [ROW, [1], ROW]}
            )
            assert reply.headers["X-Cache"] == status
            assert reply.json()["results"][0]["execution"]["fallback_used"] is True
            assert spend.await_count == index and spend.await_args.args[-1] == 3


@pytest.fixture
def redis_url():
    url = os.getenv("GATEWAY_TEST_REDIS_URL")
    if not url:
        pytest.skip("Set GATEWAY_TEST_REDIS_URL to a test Redis instance")
    return url


def test_redis_limits_are_atomic_across_workers(protected, cached_manifest, redis_url, monkeypatch):
    monkeypatch.setenv("GATEWAY_REDIS_URL", redis_url)
    namespace = os.environ["GATEWAY_LIMIT_NAMESPACE"]
    scope = hashlib.sha256(json.dumps([namespace, "alice"]).encode()).hexdigest()
    prefix = f"ig:limits:{{{scope}}}:"
    alice, bob = protected["alice"], protected["bob"]
    barrier = Barrier(2, timeout=5)

    def race(client):
        barrier.wait()
        return client.post(URL, headers=alice, json={"input": ROW})

    with (
        TestClient(create_app()) as first,
        TestClient(create_app()) as second,
        Redis.from_url(redis_url) as db,
    ):
        assert first.post(URL, headers=alice, json={"input": ROW}).headers["X-Cache"] == "MISS"
        with ThreadPoolExecutor(max_workers=2) as pool:
            replies = list(pool.map(race, (first, second)))
        assert sorted(r.status_code for r in replies) == [200, 429]
        assert next(r for r in replies if r.status_code == 200).headers["X-Cache"] == "HIT"
        denied = next(r for r in replies if r.status_code == 429)
        assert denied.json()["code"] == "rate_limited"
        assert 1 <= int(denied.headers["Retry-After"]) <= 60
        assert second.post(URL, headers=bob, json={"input": ROW}).headers["X-Cache"] == "MISS"
        assert 0 < db.ttl(prefix + "requests") <= 60
        assert 0 < db.ttl(prefix + "rows") <= 86400
        # End only this test's minute. The daily budget must survive on both workers.
        db.expire(prefix + "requests", 0)
        too_many = second.post(URL + "-batch", headers=alice, json={"inputs": [ROW] * 3})
        assert too_many.status_code == 429 and too_many.json()["code"] == "quota_exceeded"
        assert not db.exists(prefix + "requests")
        exact = first.post(URL + "-batch", headers=alice, json={"inputs": [ROW] * 2})
        assert exact.status_code == 200
        assert second.post(URL, headers=alice, json={"input": ROW}).status_code == 429
        db.expire(prefix + "rows", 0)
        assert second.post(URL, headers=alice, json={"input": ROW}).status_code == 200


def test_partial_hits_preserve_positions_and_skip_duplicate_work(
    cached_manifest, memory_cache, monkeypatch
):
    app = create_app()
    with TestClient(app) as client:
        app.state.cache = memory_cache
        backend = app.state.deployments["affine"].primary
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
        metrics = client.get("/metrics").text
        assert 'gateway_cache_rows_total{outcome="hit"} 2\n' in metrics
        assert 'gateway_cache_rows_total{outcome="miss"} 3\n' in metrics
        assert "gateway_batch_size_rows_sum 3\n" in metrics


@pytest.mark.anyio
async def test_cache_groups_only_compatible_reads_and_writes(memory_cache):
    metrics = Metrics()
    backend = Mock(cache_identity="v1")
    backend.spec.output_shape = [1]
    backend.spec.cache_ttl_seconds = 30
    deadline = asyncio.get_running_loop().time() + 5

    async def predict(tenant, value):
        async def compute(rows):
            return [[value + (10 if tenant == "bob" else 0)]]

        return await memory_cache.predict(
            tenant, "m", backend, [[value]], deadline, compute, metrics
        )

    for status in ("MISS", "HIT"):
        replies = await asyncio.gather(predict("alice", 1), predict("alice", 2), predict("bob", 1))
        assert replies == [([[n]], status) for n in (1, 2, 11)]
    assert metrics.io_calls["cache_read"] == memory_cache.client.mget.await_count == 4
    assert metrics.io_calls["cache_write"] == 2
    assert memory_cache.client.pipeline.call_count == memory_cache.client.set.await_count == 1
    assert memory_cache.client.set.await_args.kwargs == {"ex": 30}
    assert not memory_cache.pending


def test_identity_changes_invalidate_saved_rows(cached_manifest, memory_cache):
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


def test_unavailable_cache_and_bad_values_do_not_break_inference(cached_manifest, memory_cache):
    async def stalled(keys):
        await asyncio.Event().wait()

    app = create_app()
    with TestClient(app) as client:
        app.state.cache = memory_cache
        memory_cache.client.mget.side_effect = stalled
        response = client.post(URL, json={"input": ROW})
        assert response.headers["X-Cache"] == "BYPASS"
        assert response.json()["output"] == [5, -1]
        memory_cache.client.mget.side_effect = ConnectionError("private endpoint")
        assert client.post(URL, json={"input": ROW}).headers["X-Cache"] == "BYPASS"
        memory_cache.client.mget.side_effect = [[bytes(40)]]
        memory_cache.client.set.side_effect = ConnectionError
        response = client.post(URL, json={"input": ROW})
        assert response.headers["X-Cache"] == "MISS"
        assert response.json()["output"] == [5, -1]
        memory_cache.client.set.assert_awaited_once()
        metrics = client.get("/metrics").text
        assert 'gateway_cache_rows_total{outcome="bypass"} 2\n' in metrics
        assert 'gateway_cache_read_failures_total{outcome="timeout"} 1\n' in metrics
        assert 'gateway_cache_read_failures_total{outcome="error"} 1\n' in metrics
        assert "private endpoint" not in metrics


def test_failed_batch_does_not_publish_earlier_chunks(cached_manifest, memory_cache, monkeypatch):
    app = create_app()
    with TestClient(app) as client:
        app.state.cache = memory_cache
        backend = app.state.deployments["affine"].primary
        rows = [[i, 0, 0, 0] for i in range(backend.spec.max_batch_size + 1)]
        with monkeypatch.context() as patch:
            patch.setattr(
                backend, "_predict", Mock(side_effect=[[[0, 0]] * (len(rows) - 1), ValueError()])
            )
            assert client.post(URL + "-batch", json={"inputs": rows}).status_code == 502
        memory_cache.client.pipeline.assert_not_called()
        memory_cache.client.set.assert_not_awaited()
        assert client.post(URL, json={"input": rows[0]}).headers["X-Cache"] == "MISS"


def test_redis_shares_results_until_expiry(cached_manifest, redis_url, monkeypatch):
    monkeypatch.setenv("GATEWAY_REDIS_URL", redis_url)
    monkeypatch.setenv("GATEWAY_CACHE_NAMESPACE", uuid4().hex)
    with TestClient(create_app()) as first, TestClient(create_app()) as second:
        assert first.post(URL, json={"input": ROW}).headers["X-Cache"] == "MISS"
        shared = second.post(URL, json={"input": ROW})
        assert shared.headers["X-Cache"] == "HIT"
        assert shared.json()["output"] == [5, -1]
        time.sleep(2.1)
        assert second.post(URL, json={"input": ROW}).headers["X-Cache"] == "MISS"


def test_shared_cache_tracks_deployment_and_rollback(register, redis_url, monkeypatch):
    base = register(active="1", cache_ttl_seconds=60)
    deploy = base + "/deployment"
    monkeypatch.setenv("GATEWAY_REDIS_URL", redis_url)
    monkeypatch.setenv("GATEWAY_CACHE_NAMESPACE", uuid4().hex)

    def check(worker, expected, cache, **pin):
        reply = worker.post(base + "/predict", json={"input": ROW, **pin})
        assert reply.status_code == 200 and reply.headers["X-Cache"] == cache
        assert reply.json()["execution"]["version"] == expected
        assert reply.json()["output"] == [5, -1]

    with TestClient(create_app()) as first, TestClient(create_app()) as second:
        check(first, "1", "MISS")
        second.put(deploy, json={"active_version": "2", "expected_revision": 1}).raise_for_status()
        check(first, "2", "MISS")
        first.post(deploy + "/rollback", json={"expected_revision": 2}).raise_for_status()
        check(second, "1", "HIT")
        check(second, "2", "HIT", version="2")
