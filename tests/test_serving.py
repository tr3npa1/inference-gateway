import pytest
from pydantic import ValidationError

from inference_gateway.serving import BackendCapabilities, BackendKind


def deployment(backend: BackendKind, batch_limit: int | None) -> BackendCapabilities:
    return BackendCapabilities(
        backend=backend,
        runtime=backend.value,
        device="cpu",
        precision="fp32",
        input_contract="input-v1",
        output_contract="output-v1",
        max_concurrent_executions=3,
        max_tensor_batch_size=batch_limit,
    )


@pytest.mark.parametrize(
    ("backend", "batch_limit", "can_batch"),
    [
        (BackendKind.ONNX, 1, False),
        (BackendKind.PYTORCH, 2, True),
        (BackendKind.LOCAL_LLM, None, False),
    ],
)
def test_dynamic_batching_eligibility(
    backend: BackendKind, batch_limit: int | None, can_batch: bool
) -> None:
    assert deployment(backend, batch_limit).supports_dynamic_batching is can_batch


@pytest.mark.parametrize("backend", [BackendKind.ONNX, BackendKind.PYTORCH])
def test_tensor_backend_requires_batch_limit(backend: BackendKind) -> None:
    with pytest.raises(ValidationError, match="requires a tensor batch size limit"):
        deployment(backend, None)


def test_chat_backend_rejects_tensor_batch_limit() -> None:
    with pytest.raises(ValidationError, match="individual conversations"):
        deployment(BackendKind.LOCAL_LLM, 1)
