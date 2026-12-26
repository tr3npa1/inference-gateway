from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from time import sleep
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy.exc import OperationalError

from api.main import create_app
from api.middleware import APIError
from api.router import request_bucket
from registry.model_registry import (
    CanaryPolicy,
    evaluate,
    record_outcome,
    summarize,
    verify_artifact,
)
from reliability.circuit_breaker import CircuitOpen, ExecutionTimeout
from reliability.fallbacks import ModelRoute
from serving.batcher import BackendBusy, BackendFailure

ROW = [1, 2, 3, 4]


def bucket_id(bucket: int) -> UUID:
    midpoint = (2 * bucket + 1) * (1 << 32) // 200
    return UUID(int=midpoint << 96, version=4)


def test_server_uuid_buckets_cover_the_full_range():
    assert request_bucket("00000000-0000-4000-8000-000000000000") == 0
    assert request_bucket("ffffffff-ffff-4fff-bfff-ffffffffffff") == 99
    assert [request_bucket(str(bucket_id(i))) for i in range(100)] == list(range(100))
    # Uniformly spaced UUID prefixes exercise every threshold without random tolerances.
    distribution = Counter(request_bucket(str(UUID(int=i << 112, version=4))) for i in range(65536))
    assert set(distribution.values()) == {655, 656}


@pytest.mark.parametrize("percent", [0, -1, 101, 50.5, True, "10"])
def test_invalid_weights_are_rejected(percent):
    with pytest.raises(ValidationError):
        CanaryPolicy(version="2", percent=percent)


@pytest.fixture
def catalog(register):
    return register(
        active="1",
        cache_ttl_seconds=60,
        failure_threshold=10,
        extra={"3": {}, "bad": {"input_contract": "different-order"}},
    )


def test_invalid_candidates_never_change_the_deployment(catalog):
    url = catalog + "/deployment"
    with TestClient(create_app()) as client:
        for stable, candidate, fallback, status in [
            (None, "2", None, 422),
            ("1", "1", None, 422),
            ("1", "2", "2", 422),
            ("1", "missing", None, 404),
            ("1", "bad", None, 422),
            ("3", "2", None, 422),
        ]:
            body = {
                "expected_revision": 1,
                "active_version": stable,
                "canary": {"version": candidate, "percent": 10},
                "fallback_version": fallback,
            }
            response = client.put(url, json=body)
            assert response.status_code == status
            assert response.json()["code"] == (
                "invalid_canary" if status == 422 else "version_not_found"
            )
        assert client.get(url).json() == {"active_version": "1", "revision": 1}


def test_weighted_http_split_preserves_pins_batches_and_cache(catalog, memory_cache, monkeypatch):
    deploy = catalog + "/deployment"
    policy = {"active_version": "1", "canary": {"version": "2", "percent": 25}}
    with TestClient(create_app()) as admin:
        assert admin.put(deploy, json=policy | {"expected_revision": 1}).json()["revision"] == 2
    with TestClient(create_app()) as client:
        client.app.state.cache = memory_cache
        assert client.get(deploy).json()["canary"]["percent"] == 25
        buckets = iter(range(100))
        counts = Counter()
        with monkeypatch.context() as patch:
            patch.setattr("api.middleware.uuid4", lambda: bucket_id(next(buckets)))
            for i in range(100):
                batch = i % 2 == 0
                url = catalog + ("/predict-batch" if batch else "/predict")
                body = {"inputs": [ROW, [0], ROW]} if batch else {"input": ROW}
                response = client.post(url, json=body, headers={"X-Request-ID": "ignore-me"})
                assert response.status_code == 200
                assert response.headers["X-Request-ID"] == str(bucket_id(i))
                rows = response.json()["results"] if batch else [response.json()]
                if batch:
                    assert rows.pop(1)["error"]["code"] == "invalid_shape"
                expected = "2" if i < 25 else "1"
                assert response.headers["X-Cache"] == ("HIT" if counts[expected] else "MISS")
                for row in rows:
                    assert row["execution"]["version"] == expected
                    assert row["execution"]["fallback_used"] is False
                    assert row["output"] == [5, -1]
                counts[expected] += 1
        assert counts == {"1": 75, "2": 25}
        for version in ("1", "2"):
            pin = client.post(catalog + "/predict", json={"version": version, "input": [9] * 4})
            assert pin.json()["execution"]["version"] == version
        assert client.get(deploy + "/health").json()["window"]["samples"] == 1
        promoted = {"active_version": "2", "expected_revision": 2}
        assert client.put(deploy, json=promoted).json() == {"active_version": "2", "revision": 3}
        assert (
            client.post(catalog + "/predict", json={"input": ROW}).json()["execution"]["version"]
            == "2"
        )


def rollout(**options) -> dict:
    return {
        "active_version": "1",
        "expected_revision": 1,
        "canary": {"version": "2", "percent": 100, "min_samples": 4, "window_size": 4} | options,
    }


def test_healthy_window_slides_and_only_policy_changes_reset_it(catalog):
    deploy = catalog + "/deployment"
    name = catalog.split("/")[-1]
    policy = rollout(max_error_percent=25)
    with TestClient(create_app()) as client:
        assert client.put(deploy, json=policy).status_code == 200
        candidate = client.app.state.routing.pinned(name, "2")
        run = candidate._predict
        candidate._predict = Mock(side_effect=ValueError)
        assert client.post(catalog + "/predict", json={"input": ROW}).status_code == 502
        candidate._predict = run
        for _ in range(3):
            result = client.post(catalog + "/predict-batch", json={"inputs": [ROW] * 10})
            assert all(r["execution"]["version"] == "2" for r in result.json()["results"])
        unchanged = policy | {"expected_revision": 2}
        assert client.put(deploy, json=unchanged).json()["revision"] == 2
        window = client.get(deploy + "/health").json()["window"]
        assert window["samples"] == 4 and window["failures"] == 1 and window["error_percent"] == 25
        client.post(catalog + "/predict", json={"input": ROW}).raise_for_status()
        health = client.get(deploy + "/health").json()
        assert health["window"]["samples"] == 4 and health["window"]["failures"] == 0
        assert health["last_rollback"] is None
        changed = rollout(percent=30) | {"expected_revision": 2}
        assert client.put(deploy, json=changed).json()["revision"] == 3
        assert client.get(deploy + "/health").json()["window"]["samples"] == 0


def test_failures_masked_by_fallback_roll_back_across_workers(catalog):
    deploy = catalog + "/deployment"
    name = catalog.split("/")[-1]
    policy = rollout(max_error_percent=25) | {"fallback_version": "3"}
    with TestClient(create_app()) as first, TestClient(create_app()) as second:
        assert first.put(deploy, json=policy).json()["revision"] == 2
        for worker in (first, second):
            ok = worker.post(catalog + "/predict", json={"input": ROW})
            assert ok.json()["execution"]["version"] == "2"
            candidate = worker.app.state.routing.pinned(name, "2")
            candidate._predict = Mock(side_effect=RuntimeError("candidate failure"))
        for attempt, worker in enumerate((first, second), 1):
            reply = worker.post(catalog + "/predict", json={"input": ROW})
            assert reply.json()["execution"]["version"] == "3"
            assert reply.json()["execution"]["fallback_used"] is True
            if attempt == 1:
                assert second.get(deploy + "/health").json()["window"]["failures"] == 1
        for worker in (first, second):
            assert worker.get(deploy).json() == {
                "active_version": "1",
                "revision": 3,
                "fallback_version": "3",
            }
            result = worker.post(catalog + "/predict", json={"input": ROW}).json()
            assert result["execution"]["version"] == "1"
            assert result["execution"]["fallback_used"] is False
    with TestClient(create_app()) as restarted:
        health = restarted.get(deploy + "/health").json()
        assert health["canary"] is None and health["window"]["samples"] == 0
        reason = health["last_rollback"]
        assert reason["reason"] == "error_rate" and reason["revision"] == 3
        assert reason["window"]["samples"] == 4 and reason["window"]["error_percent"] == 50
        assert reason["from_version"] == "2" and reason["to_version"] == "1"


def test_two_point_regression_rolls_back_at_the_boundary(catalog):
    url = catalog + "/deployment"
    policy = rollout(stable_error_percent=1, min_samples=100, window_size=100)
    with TestClient(create_app()) as client:
        client.put(url, json=policy).raise_for_status()
        name = catalog.split("/")[-1]
        candidate = client.app.state.routing.pinned(name, "2")
        for _ in range(98):
            client.post(catalog + "/predict", json={"input": ROW}).raise_for_status()
        candidate._predict = Mock(side_effect=ValueError)
        for _ in range(2):
            assert client.post(catalog + "/predict", json={"input": ROW}).status_code == 502
        assert client.get(url + "/health").json()["window"]["error_percent"] == 2
        assert client.post(catalog + "/predict", json={"input": ROW}).status_code == 502
        health = client.get(url + "/health").json()
        assert health["canary"] is None and health["active_version"] == "1"
        assert health["last_rollback"]["window"]["error_percent"] == 3
        assert health["last_rollback"]["reason"] == "error_rate"


def test_slow_successes_roll_back_after_minimum(catalog):
    deploy = catalog + "/deployment"
    name = catalog.split("/")[-1]
    with TestClient(create_app()) as client:
        assert client.put(deploy, json=rollout(max_p95_ms=10)).status_code == 200
        candidate = client.app.state.routing.pinned(name, "2")
        original = candidate._predict

        def slow(rows):
            sleep(0.025)
            return original(rows)

        candidate._predict = slow
        for i in range(4):
            reply = client.post(catalog + "/predict", json={"input": ROW})
            assert reply.json()["execution"]["version"] == "2"
            assert client.get(deploy).json()["revision"] == (2 if i < 3 else 3)
        record = client.get(deploy + "/health").json()["last_rollback"]
        assert record["reason"] == "latency" and record["window"]["p95_ms"] > 10
        next_reply = client.post(catalog + "/predict", json={"input": ROW})
        assert next_reply.json()["execution"]["version"] == "1"


def test_cold_candidate_load_failures_restore_stable(catalog, monkeypatch):
    deploy = catalog + "/deployment"
    with TestClient(create_app()) as admin:
        assert admin.put(deploy, json=rollout(min_samples=2)).status_code == 200

    def unavailable(root, spec):
        if spec.version == "2":
            raise APIError(422, "invalid_artifact", "internal storage detail")
        return verify_artifact(root, spec)

    monkeypatch.setattr("api.router.verify_artifact", unavailable)
    with TestClient(create_app()) as worker:
        url = catalog + "/predict"
        pin = worker.post(url, json={"version": "2", "input": ROW})
        assert pin.status_code == 422
        assert worker.get(deploy + "/health").json()["window"]["samples"] == 0
        for _ in range(2):
            reply = worker.post(url, json={"input": ROW})
            assert reply.status_code == 503 and reply.json()["code"] == "candidate_unavailable"
            assert "internal storage detail" not in reply.text
        assert worker.get(deploy).json() == {"active_version": "1", "revision": 3}
        assert worker.post(url, json={"input": ROW}).json()["execution"]["version"] == "1"


def test_manual_rollback_aborts_canary_or_restores_previous_stable(catalog):
    deploy = catalog + "/deployment"
    undo = deploy + "/rollback"
    with TestClient(create_app()) as client:
        assert client.post(undo, json={"expected_revision": 1}).status_code == 409
        assert client.put(deploy, json=rollout()).status_code == 200
        assert (
            client.post(undo, json={"expected_revision": 1}).json()["code"] == "revision_conflict"
        )
        aborted = client.post(undo, json={"expected_revision": 2}).json()
        assert aborted["active_version"] == "1" and aborted["canary"] is None
        assert aborted["revision"] == 3 and aborted["last_rollback"]["reason"] == "manual"
        assert (
            client.put(deploy, json={"active_version": "2", "expected_revision": 3}).status_code
            == 200
        )
    with TestClient(create_app()) as client:
        restored = client.post(undo, json={"expected_revision": 4}).json()
        assert restored["active_version"] == "1" and restored["revision"] == 5
        assert restored["previous_stable_version"] is None
        assert client.post(undo, json={"expected_revision": 5}).status_code == 409
        client.put(
            deploy, json={"active_version": "bad", "expected_revision": 5}
        ).raise_for_status()
        denied = client.post(undo, json={"expected_revision": 6})
        assert denied.status_code == 409 and denied.json()["code"] == "no_rollback_target"


def test_late_candidate_failure_cannot_undo_replaced_policy(catalog):
    deploy = catalog + "/deployment"
    name = catalog.split("/")[-1]
    started, release = Event(), Event()

    def fail_late(rows):
        started.set()
        assert release.wait(10)
        raise ValueError

    with TestClient(create_app()) as client, ThreadPoolExecutor(max_workers=1) as pool:
        assert client.put(deploy, json=rollout(min_samples=2)).status_code == 200
        candidate = client.app.state.routing.pinned(name, "2")
        candidate._predict = Mock(side_effect=ValueError)
        url = catalog + "/predict"
        assert client.post(url, json={"input": ROW}).status_code == 502
        candidate._predict = fail_late
        pending = pool.submit(client.post, url, json={"input": ROW})
        try:
            assert started.wait(5)
            edit = rollout(percent=30, min_samples=2) | {"expected_revision": 2}
            assert client.put(deploy, json=edit).json()["revision"] == 3
        finally:
            release.set()
        assert pending.result(timeout=10).status_code == 502
        health = client.get(deploy + "/health").json()
        assert health["revision"] == 3 and health["canary"]["percent"] == 30
        assert health["window"]["samples"] == 0 and health["last_rollback"] is None


def test_concurrent_candidate_failures_trigger_one_rollback(catalog):
    deploy = catalog + "/deployment"
    name = catalog.split("/")[-1]
    barrier = Barrier(2, timeout=10)

    def fail_together(rows):
        barrier.wait()
        raise ValueError

    with TestClient(create_app()) as a, TestClient(create_app()) as b:
        policy = rollout(min_samples=2)
        assert a.put(deploy, json=policy).status_code == 200
        for worker in (a, b):
            worker.app.state.routing.pinned(name, "2")._predict = fail_together
        with ThreadPoolExecutor(max_workers=2) as pool:
            errors = [
                pool.submit(worker.post, catalog + "/predict", json={"input": ROW})
                for worker in (a, b)
            ]
            assert [result.result().status_code for result in errors] == [502, 502]
        health = a.get(deploy + "/health").json()
        assert health["revision"] == 3 and health["canary"] is None
        assert health["last_rollback"]["window"]["failures"] == 2
        assert b.put(deploy, json=policy | {"expected_revision": 2}).status_code == 409
        assert (
            b.post(catalog + "/predict", json={"input": ROW}).json()["execution"]["version"] == "1"
        )


@pytest.mark.parametrize(
    "options",
    [
        {"min_samples": 1},
        {"min_samples": 5, "window_size": 4},
        {"window_size": 1001},
        {"max_error_percent": -1},
        {"max_error_percent": 101},
        {"stable_error_percent": -1},
        {"max_p95_ms": 0},
        {"max_p95_ms": float("inf")},
    ],
)
def test_bad_health_limits_fail_validation(options):
    with pytest.raises(ValidationError):
        CanaryPolicy(version="2", percent=10, **options)


def test_error_window_requires_minimum_and_multiple_failures():
    relative = CanaryPolicy(version="2", percent=10, stable_error_percent=1)
    assert evaluate(relative, [None] * 2 + [5] * 98) is None
    assert evaluate(relative, [None] * 3 + [5] * 97) == "error_rate"
    assert evaluate(relative, [None] + [5] * 19) is None
    policy = CanaryPolicy(version="2", percent=10, min_samples=4, max_error_percent=40)
    assert evaluate(policy, [None, None, None]) is None
    assert evaluate(policy, [None, None, 2, 4, 6]) is None  # exactly 40%
    assert evaluate(policy, [None, None, 2, 4]) == "error_rate"
    strict = CanaryPolicy(version="2", percent=1, min_samples=2, max_error_percent=0)
    assert evaluate(strict, [None, 2]) is None
    assert evaluate(strict, [None, None]) == "error_rate"
    assert summarize([None, None]).p95_ms is None


def test_success_latency_uses_nearest_rank_and_ignores_one_outlier():
    policy = CanaryPolicy(version="2", percent=100, min_samples=4, max_p95_ms=10)
    assert summarize([*range(1, 21), None]).p95_ms == 19
    assert evaluate(policy, [1, 1, 1, 50]) is None
    assert evaluate(policy, [None, 3, 12, 15]) is None
    assert evaluate(policy, [1, 1, 10, 10]) is None
    assert evaluate(policy, [1, 1, 11, 11]) == "latency"
    assert evaluate(policy, [1] * 38 + [11, 11]) is None


def test_candidate_accounting_before_fallback_excludes_nonexecution(
    fallback_manifest, memory_cache, monkeypatch
):
    # Substitute only the registry resolution and its database writer.
    with TestClient(create_app()) as client:
        state = client.app.state
        backend, spare = state.deployments["affine"].primary, state.deployments["affine"].fallback
        state.cache = memory_cache
        state.routing = Mock()
        state.routing.lookup = AsyncMock(return_value=ModelRoute(backend, spare, canary_revision=7))
        reports = Mock()
        monkeypatch.setattr("reliability.fallbacks.record_outcome", reports)
        url = "/v1/models/affine/predict"
        row = [1, 2, 3, 4]
        assert client.post(url, json={"input": [1]}).status_code == 422
        assert client.post(url + "-batch", json={"inputs": [[1]]}).status_code == 200
        reports.assert_not_called()
        for cache in ("MISS", "HIT"):
            assert client.post(url, json={"input": row}).headers["X-Cache"] == cache
        assert reports.call_count == 1
        assert reports.call_args.args[:4] == (state.routing.engine, "affine", 7, "1")
        assert reports.call_args.args[4] >= 0
        batch = [row, *[[i, 0, 0, 0] for i in range(9)]]
        reply = client.post(url + "-batch", json={"inputs": batch})
        assert reply.headers["X-Cache"] == "PARTIAL" and reports.call_count == 2
        backend.infer_batch = AsyncMock(
            side_effect=[
                BackendBusy(),
                TimeoutError(),
                CircuitOpen(30),
                ExecutionTimeout(),
                BackendFailure(),
            ]
        )
        body = {"input": [10, 0, 0, 0]}
        assert client.post(url, json=body).status_code == 503
        assert client.post(url, json=body).status_code == 504
        for count in (2, 3, 4):
            reply = client.post(url, json=body)
            assert reply.json()["execution"]["fallback_used"]
            assert reports.call_count == count
        assert [call.args[-1] for call in reports.call_args_list[-2:]] == [None, None]
        metrics = client.get("/metrics").text
        assert 'gateway_canary_attempts_total{outcome="success"} 2\n' in metrics
        assert 'gateway_canary_attempts_total{outcome="failure"} 2\n' in metrics
        assert "gateway_fallbacks_total 3\n" in metrics


def test_health_write_outage_does_not_expose_sql_or_replace_prediction(caplog):
    engine = Mock()
    engine.begin.side_effect = OperationalError("private statement", {}, Exception("secret"))
    record_outcome(engine, "demo", 5, "2", 1.0)
    assert "Could not record candidate outcome" in caplog.text
    assert "private" not in caplog.text and "secret" not in caplog.text
