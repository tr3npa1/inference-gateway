"""Contracts for one loaded model deployment and its scheduler."""

from collections.abc import Sequence
from enum import StrEnum
from typing import Annotated, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Identifier = Annotated[str, Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9._:-]*$")]
Capacity = Annotated[int, Field(gt=0, strict=True)]


class BackendKind(StrEnum):
    ONNX = "onnx"
    PYTORCH = "pytorch"
    LOCAL_LLM = "local-llm"
    EDGE_NATIVE = "edge-native"


class BackendCapabilities(BaseModel):
    """Limits of this loaded artifact and runtime configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    backend: BackendKind
    runtime: Identifier
    device: Identifier
    precision: Identifier
    input_contract: Identifier
    output_contract: Identifier
    max_concurrent_executions: Capacity
    # None for non-tensor APIs, 1 for fixed batch-one models, N for dynamic sizes 1..N.
    max_tensor_batch_size: Capacity | None

    @model_validator(mode="after")
    def validate_tensor_limit(self) -> Self:
        if self.backend == BackendKind.EDGE_NATIVE and self.max_tensor_batch_size != 1:
            raise ValueError("The edge detector requires tensor batch size 1")
        if self.backend == BackendKind.LOCAL_LLM and self.max_tensor_batch_size is not None:
            raise ValueError("The chat adapter accepts individual conversations")
        if self.max_tensor_batch_size is None and self.backend in (
            BackendKind.ONNX,
            BackendKind.PYTORCH,
        ):
            raise ValueError("A tensor adapter requires a tensor batch size limit")
        return self

    @property
    def supports_dynamic_batching(self) -> bool:
        return self.max_tensor_batch_size is not None and self.max_tensor_batch_size > 1


class Backend[Input, Output](Protocol):
    @property
    def capabilities(self) -> BackendCapabilities: ...

    async def is_ready(self) -> bool: ...

    async def infer(self, item: Input, *, deadline: float) -> Output:
        """Run one item within the caller's local monotonic deadline."""
        ...

    async def aclose(self) -> None: ...


class TensorBatchBackend[Input, Output](Backend[Input, Output], Protocol):
    async def infer_batch(self, items: Sequence[Input], *, deadline: float) -> Sequence[Output]:
        """Execute one tensor batch and preserve the input order."""
        ...
