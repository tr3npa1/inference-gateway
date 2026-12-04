from fastapi.testclient import TestClient

from inference_gateway.main import create_app


def test_liveness_does_not_require_startup() -> None:
    client = TestClient(create_app())
    try:
        response = client.get("/health/live")
        assert response.status_code == 200
        assert response.json() == {"status": "alive"}
    finally:
        client.close()


def test_readiness_follows_the_application_lifespan() -> None:
    app = create_app()
    probe = TestClient(app)
    try:
        before = probe.get("/health/ready")
        assert before.status_code == 503
        assert before.json() == {"status": "unavailable"}

        with TestClient(app) as running:
            ready = running.get("/health/ready")
            assert ready.status_code == 200
            assert ready.json() == {"status": "ready"}
            assert ready.headers["cache-control"] == "no-store"

        after = probe.get("/health/ready")
        assert after.status_code == 503
        assert after.json() == {"status": "unavailable"}
    finally:
        probe.close()
