"""Tensor deployment specifications and startup loading for manifest-based models."""

from contextlib import AsyncExitStack
from math import prod
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from inference_gateway.serving import BackendKind, Capacity, Identifier

if TYPE_CHECKING:
    from inference_gateway.tensor import TensorBackend

Shape = Annotated[tuple[Capacity, ...], Field(min_length=1, max_length=8)]
MAX_ITEMS = 64
MAX_VALUES = 4_194_304


class Deployment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Identifier
    backend: Literal[BackendKind.ONNX, BackendKind.PYTORCH]
    artifact: Path
    device: Literal["cpu", "cuda:0"] = "cpu"
    input_contract: Identifier
    output_contract: Identifier
    input_shape: Shape
    output_shape: Shape
    max_batch_size: Annotated[Capacity, Field(le=MAX_ITEMS)] = 1

    @model_validator(mode="after")
    def check_size(self) -> Self:
        if max(prod(self.input_shape), prod(self.output_shape)) * self.max_batch_size > MAX_VALUES:
            raise ValueError("Configured tensor batch exceeds the element limit")
        return self


def load_deployments(path: Path | None, resources: AsyncExitStack) -> dict[str, "TensorBackend"]:
    if path is None:
        return {}

    from inference_gateway.tensor import TensorBackend

    specs = TypeAdapter(dict[Identifier, Deployment]).validate_json(path.read_bytes())
    loaded = {}
    for name, spec in specs.items():
        artifact = (path.parent / spec.artifact).resolve(strict=True)
        backend = TensorBackend.load(spec, artifact)
        resources.push_async_callback(backend.aclose)
        loaded[name] = backend
    return loaded
