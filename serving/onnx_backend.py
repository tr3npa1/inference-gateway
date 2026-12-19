"""Validate one ONNX session before accepting traffic."""

from pathlib import Path

import numpy as np

from serving.tensor import Deployment, Runner


def onnx_runner(spec: Deployment, artifact: Path) -> Runner:
    import onnxruntime as ort

    provider = "CPUExecutionProvider" if spec.device == "cpu" else "CUDAExecutionProvider"
    if provider not in ort.get_available_providers():
        raise ValueError(f"Unavailable ONNX execution provider: {provider}")
    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(artifact), sess_options=options, providers=[provider])
    if session.get_providers()[0] != provider:
        raise ValueError(f"ONNX session did not activate {provider}")
    session.disable_fallback()
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("Tensor serving requires one input and one output")
    for node, shape in ((inputs[0], spec.input_shape), (outputs[0], spec.output_shape)):
        dims = node.shape
        if node.type != "tensor(float)" or dims is None or len(dims) != len(shape) + 1:
            raise ValueError(f"Unexpected type or rank for {node.name}")
        if isinstance(dims[0], int) and (dims[0] != 1 or spec.max_batch_size != 1):
            raise ValueError(f"Incompatible batch dimension for {node.name}")
        if any(isinstance(d, int) and d != size for d, size in zip(dims[1:], shape, strict=True)):
            raise ValueError(f"Incompatible sample shape for {node.name}")

    def run(batch: np.ndarray) -> np.ndarray:
        return session.run([outputs[0].name], {inputs[0].name: batch})[0]

    return run
