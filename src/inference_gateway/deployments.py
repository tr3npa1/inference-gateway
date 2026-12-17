"""Tensor deployment specifications and startup loading for manifest-based models."""

from contextlib import AsyncExitStack
from dataclasses import dataclass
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
    cache_ttl_seconds: int = Field(default=0, strict=True, ge=0, le=2_147_483_647)
    failure_threshold: Capacity = 3
    cooldown_seconds: float = Field(default=30, strict=True, gt=0, allow_inf_nan=False)
    execution_timeout_seconds: float = Field(default=30, strict=True, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_size(self) -> Self:
        if max(prod(self.input_shape), prod(self.output_shape)) * self.max_batch_size > MAX_VALUES:
            raise ValueError("Configured tensor batch exceeds the element limit")
        return self


class ManifestDeployment(Deployment):
    # Routing policy must not change the primary model's cache fingerprint.
    fallback: Deployment | None = Field(default=None, exclude=True)


@dataclass(frozen=True, slots=True)
class ModelRoute:
    """One request's selection. A registry spare is pinned by version until needed."""

    primary: "TensorBackend"
    fallback: "TensorBackend | str | None" = None


def compatible(primary: "TensorBackend", spare: "TensorBackend") -> bool:
    """Allow different runtimes and batch limits, but only an identical FP32 interface."""
    left, right = primary.capabilities, spare.capabilities
    return (
        primary.spec.version != spare.spec.version
        and primary.spec.input_shape == spare.spec.input_shape
        and primary.spec.output_shape == spare.spec.output_shape
        and left.input_contract == right.input_contract
        and left.output_contract == right.output_contract
        and left.precision == right.precision == "fp32"
    )


def load_deployments(
    path: Path | None,
    resources: AsyncExitStack,
    *,
    batch_window_ms: float = 0,
    queue_batches: int | None = None,
) -> tuple[dict[str, "TensorBackend"], dict[str, "TensorBackend"]]:
    if path is None:
        return {}, {}

    from inference_gateway.tensor import TensorBackend

    def load(spec: Deployment) -> TensorBackend:
        artifact = (path.parent / spec.artifact).resolve(strict=True)
        backend = TensorBackend.load(
            spec, artifact, batch_window_ms=batch_window_ms, queue_batches=queue_batches
        )
        resources.push_async_callback(backend.aclose)
        return backend

    specs = TypeAdapter(dict[Identifier, ManifestDeployment]).validate_json(path.read_bytes())
    loaded, fallbacks = {}, {}
    for name, spec in specs.items():
        loaded[name] = load(spec)
        if spec.fallback is not None:
            spare = load(spec.fallback)
            if not compatible(loaded[name], spare):
                raise ValueError(f"Incompatible fallback for {name}")
            fallbacks[name] = spare
    return loaded, fallbacks
