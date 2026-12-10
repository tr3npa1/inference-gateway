import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def manifest(tmp_path_factory: pytest.TempPathFactory) -> Path:
    for module in ("numpy", "onnx", "onnxruntime", "torch"):
        pytest.importorskip(module)
    directory = tmp_path_factory.mktemp("affine")
    script = Path(__file__).resolve().parents[1] / "examples" / "prepare_tensor_fixture.py"
    subprocess.run([sys.executable, str(script), "--output", str(directory)], check=True)
    return directory / "models.json"
