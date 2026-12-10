"""Generate equivalent FP32 ONNX and TorchScript artifacts for local verification."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper


def prepare(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    weights = np.array([[1, 0], [2, 0], [0, 1], [0, -1]], dtype=np.float32)
    with TemporaryDirectory(dir=destination) as temporary:
        staging = Path(temporary)
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["input", "weights"], ["output"])],
            "affine",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 4])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", 2])],
            [numpy_helper.from_array(weights, name="weights")],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
        onnx.checker.check_model(model)
        onnx.save(model, staging / "affine.onnx")

        linear = torch.nn.Linear(4, 2, bias=False).eval()
        with torch.no_grad():
            linear.weight.copy_(torch.from_numpy(weights.T.copy()))
        torch.jit.script(linear).save(str(staging / "affine.pt"))

        deployments = {}
        for name, backend, artifact in (
            ("affine", "onnx", "affine.onnx"),
            ("affine-torch", "pytorch", "affine.pt"),
        ):
            deployments[name] = {
                "version": "1",
                "backend": backend,
                "artifact": artifact,
                "input_contract": "affine-features-v1",
                "output_contract": "affine-values-v1",
                "input_shape": [4],
                "output_shape": [2],
                "max_batch_size": 8,
            }
        (staging / "models.json").write_text(json.dumps(deployments, indent=2) + "\n")
        for filename in ("affine.onnx", "affine.pt", "models.json"):
            (staging / filename).replace(destination / filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/affine"))
    prepare(parser.parse_args().output)
