import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from inference_gateway.cache import PredictionCache


@pytest.fixture(autouse=True)
def local_access(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never inherit a developer's real key policy during tests."""
    monkeypatch.delenv("GATEWAY_ACCESS_FILE", raising=False)
    monkeypatch.delenv("GATEWAY_REDIS_URL", raising=False)
    monkeypatch.setenv("GATEWAY_ALLOW_ANONYMOUS", "true")


@pytest.fixture
def memory_cache(monkeypatch: pytest.MonkeyPatch) -> PredictionCache:
    """Share completed writes between requests without requiring a Redis server."""
    saved = {}
    client = Mock()
    client.mget = AsyncMock(side_effect=lambda keys: [saved.get(key) for key in keys])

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
    script = Path(__file__).resolve().parents[1] / "examples" / "prepare_tensor_fixture.py"
    subprocess.run([sys.executable, str(script), "--output", str(directory)], check=True)
    return directory / "models.json"


@pytest.fixture
def cached_manifest(manifest: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    spec = json.loads(manifest.read_text())["affine"]
    spec["artifact"] = str(manifest.parent / spec["artifact"])
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"affine": spec | {"cache_ttl_seconds": 2}, "uncached": spec}))
    monkeypatch.delenv("GATEWAY_DATABASE_URL", raising=False)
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
    monkeypatch.delenv("GATEWAY_DATABASE_URL", raising=False)
    monkeypatch.setenv("GATEWAY_MODEL_MANIFEST", str(path))
    return path
