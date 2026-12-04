import pytest
from pydantic import ValidationError

from inference_gateway.serving import BackendCapabilities, BackendKind


def deployment(**changes: object) -> BackendCapabilities:
    fields = {
        "backend": BackendKind.EDGE_NATIVE,
        "runtime": "fused-tensorrt",
        "device": "cuda:0",
        "precision": "fp16",
        "input_contract": "bdd100k-image-v1",
        "output_contract": "bdd100k-detections-v1",
        "max_tensor_batch_size": 1,
        "max_concurrent_executions": 3,
    }
    return BackendCapabilities.model_validate(fields | changes)


def test_three_native_slots_still_execute_batch_one() -> None:
    caps = deployment()
    assert caps.max_concurrent_executions == 3
    assert caps.max_tensor_batch_size == 1
    assert not caps.supports_dynamic_batching


def test_one_onnx_execution_can_combine_multiple_items() -> None:
    caps = deployment(
        backend=BackendKind.ONNX,
        runtime="ort-cpu",
        device="cpu",
        precision="fp32",
        input_contract="vector4-fp32-v1",
        output_contract="vector2-fp32-v1",
        max_tensor_batch_size=8,
        max_concurrent_executions=1,
    )
    assert caps.supports_dynamic_batching


def test_llm_concurrency_does_not_imply_a_tensor_interface() -> None:
    caps = deployment(
        backend=BackendKind.LOCAL_LLM,
        runtime="ollama",
        precision="q4-k-m",
        input_contract="chat-messages-v1",
        output_contract="chat-text-v1",
        max_tensor_batch_size=None,
    )
    assert not caps.supports_dynamic_batching


@pytest.mark.parametrize(
    "invalid",
    [
        {"max_concurrent_executions": 0},
        {"max_tensor_batch_size": -1},
        {"max_tensor_batch_size": True},
        {"max_tensor_batch_size": "4"},
        {"max_tensor_batch_size": 3},
        {"backend": BackendKind.LOCAL_LLM, "max_tensor_batch_size": 1},
        {"backend": BackendKind.ONNX, "max_tensor_batch_size": None},
        {"output_contract": ""},
        {"device": "   "},
        {"max_concurrent_requests": 8},
    ],
)
def test_invalid_deployment_metadata_is_rejected(invalid: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        deployment(**invalid)
