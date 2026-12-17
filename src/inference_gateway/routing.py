"""Resolve registered tensor versions and publish a revision-checked default."""

from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Engine, RowMapping, text

from inference_gateway.api import AdminRoute, APIError, Failure
from inference_gateway.deployments import ModelRoute, compatible
from inference_gateway.registry import Name, VersionRegistration, database, verify_artifact

if TYPE_CHECKING:
    from inference_gateway.tensor import TensorBackend


class DeploymentChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    active_version: Name | None
    fallback_version: Name | None = None
    expected_revision: Annotated[int, Field(strict=True, ge=0)]


class DeploymentState(BaseModel):
    active_version: str | None
    fallback_version: str | None = None
    revision: int


class RegistryRouting:
    def __init__(
        self,
        engine: Engine,
        root: Path,
        *,
        batch_window_ms: float = 0,
        queue_batches: int | None = None,
    ):
        self.engine = engine
        self.root = root
        self.batch_window_ms = batch_window_ms
        self.queue_batches = queue_batches
        self.loaded: dict[tuple[str, str], TensorBackend] = {}
        self.lock = Lock()
        self.closed = False

    def find(self, model: str, version: str | None) -> ModelRoute | None:
        with self.engine.connect() as conn:
            result = conn.execute(
                text("""
                    SELECT v.version, v.spec, v.sha256, m.fallback_version
                    FROM registry_models AS m
                    LEFT JOIN registry_versions AS v ON v.model = m.name
                    AND v.version = COALESCE(CAST(:pin AS text), m.active_version)
                    WHERE m.name = :model
                """),
                {"model": model, "pin": version},
            )
            row = result.mappings().one_or_none()
        if row is None:
            return None
        if row["version"] is None:
            if version is None:
                raise APIError(409, "no_active_version", "Model has no active version")
            raise APIError(404, "version_not_found", "Unknown model version")
        # Snapshot both choices together. A later edit cannot redirect an in-flight retry.
        spare = row["fallback_version"] if version is None else None
        return ModelRoute(self._load(model, row), spare)

    def pinned(self, model: str, version: str) -> "TensorBackend":
        route = self.find(model, version)
        if route is None:
            raise APIError(404, "model_not_found", "Unknown model")
        return route.primary

    def _load(self, model: str, row: RowMapping) -> "TensorBackend":
        key = (model, row["version"])
        cached = self.loaded.get(key)
        if cached is not None:
            return cached
        with self.lock:
            if self.closed:
                raise APIError(503, "unavailable", "Gateway is shutting down")
            if key not in self.loaded:
                spec = VersionRegistration(version=key[1], sha256=row["sha256"], **row["spec"])
                verify_artifact(self.root, spec)
                try:
                    from inference_gateway.tensor import TensorBackend

                    backend = TensorBackend.load(
                        spec,
                        self.root / spec.artifact,
                        batch_window_ms=self.batch_window_ms,
                        queue_batches=self.queue_batches,
                    )
                except ImportError as exc:
                    raise APIError(503, "runtime_unavailable", "Install the model runtime") from exc
                except Exception as exc:
                    raise APIError(422, "invalid_artifact", "Model warmup failed") from exc
                self.loaded[key] = backend
            return self.loaded[key]

    def drain(self) -> list["TensorBackend"]:
        with self.lock:
            self.closed = True
            loaded = list(self.loaded.values())
            self.loaded.clear()
            return loaded


router = APIRouter(
    route_class=AdminRoute,
    prefix="/v1/models",
    tags=["deployment"],
    responses={s: {"model": Failure} for s in (401, 403, 409, 503)},
)


@router.get("/{model}/deployment", response_model_exclude_defaults=True)
def get_deployment(model: Name, request: Request) -> DeploymentState:
    with database(request).connect() as conn:
        result = conn.execute(
            text("""
                SELECT active_version, fallback_version, revision
                FROM registry_models WHERE name = :m
            """),
            {"m": model},
        )
        row = result.mappings().one_or_none()
    if row is None:
        raise APIError(404, "model_not_found", "Unknown model")
    return DeploymentState(**row)


@router.put("/{model}/deployment", response_model_exclude_defaults=True)
def put_deployment(model: Name, body: DeploymentChange, request: Request) -> DeploymentState:
    current = get_deployment(model, request)
    if current.revision != body.expected_revision:
        raise APIError(409, "revision_conflict", "Deployment revision changed")
    if body.fallback_version is not None and body.active_version is None:
        raise APIError(422, "invalid_fallback", "A fallback requires an active version")
    if body.active_version is not None:
        routing = request.app.state.routing
        primary = routing.pinned(model, body.active_version)
        if body.fallback_version is not None:
            spare = routing.pinned(model, body.fallback_version)
            if not compatible(primary, spare):
                raise APIError(422, "invalid_fallback", "Expected a distinct compatible version")
    with database(request).begin() as conn:
        result = conn.execute(
            text("""
                UPDATE registry_models SET active_version = :v, fallback_version = :f,
                    revision = revision + (active_version IS DISTINCT FROM :v
                                          OR fallback_version IS DISTINCT FROM :f)::int
                WHERE name = :m AND revision = :expected
                RETURNING active_version, fallback_version, revision
            """),
            {
                "v": body.active_version,
                "f": body.fallback_version,
                "m": model,
                "expected": body.expected_revision,
            },
        )
        row = result.mappings().one_or_none()
        if row is None:
            raise APIError(409, "revision_conflict", "Deployment revision changed")
    return DeploymentState(**row)
