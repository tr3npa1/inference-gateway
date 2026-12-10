import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from inference_gateway.main import create_app


def test_real_models_match_reference_and_each_other(
    manifest: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GATEWAY_DATABASE_URL", raising=False)
    monkeypatch.setenv("GATEWAY_MODEL_MANIFEST", str(manifest))
    rows = [[i + 0.25, 0.5, -i, 0.75] for i in range(10)]
    expected = [[i + 1.25, -i - 0.75] for i in range(10)]
    parity = []
    with TestClient(create_app()) as client:
        assert client.get("/health/ready").status_code == 200
        for name, kind in (("affine", "onnx"), ("affine-torch", "pytorch")):
            url = f"/v1/models/{name}/predict"
            single = client.post(url, json={"input": rows[0], "version": "1"})
            assert single.status_code == 200
            assert single.json()["output"] == expected[0]
            identity = single.json()["execution"]
            assert identity["model"] == name and identity["backend"] == kind
            assert identity["version"] == "1" and identity["fallback_used"] is False

            batch = client.post(url + "-batch", json={"inputs": [*rows[:2], [0], *rows[2:]]})
            assert batch.status_code == 200
            results = batch.json()["results"]
            assert len(results) == len(rows) + 1
            assert results.pop(2)["error"]["code"] == "invalid_shape"
            assert all(item["execution"] == identity for item in results)
            outputs = [item["output"] for item in results]
            assert outputs == expected
            parity.append(outputs)

            invalid = client.post(url, json={"input": [1]})
            assert invalid.status_code == 422 and invalid.json()["code"] == "invalid_shape"
            pinned = client.post(url, json={"input": rows[0], "version": "missing"})
            assert pinned.status_code == 404 and pinned.json()["code"] == "version_not_found"
    assert parity[0] == parity[1]


@pytest.mark.parametrize("model", ["affine", "affine-torch"])
def test_incompatible_artifact_blocks_startup(
    model: str, manifest: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = json.loads(manifest.read_text())[model]
    spec["artifact"] = str(manifest.parent / spec["artifact"])
    spec["output_shape"] = [3]
    broken = tmp_path / "models.json"
    broken.write_text(json.dumps({model: spec}))
    monkeypatch.setenv("GATEWAY_MODEL_MANIFEST", str(broken))
    app = create_app()
    with pytest.raises(ValueError), TestClient(app):
        pass
    assert app.state.ready is False
