"""Choose one route for an entire request. The registry takes precedence over local files."""

import asyncio
from collections.abc import Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field, TypeAdapter
from sqlalchemy import Engine, RowMapping, text

from api.middleware import AdminRoute, APIError, Failure
from registry import model_registry as registry
from registry.model_registry import (
    CanaryPolicy,
    DeploymentHealth,
    Name,
    RevisionCheck,
    verify_artifact,
)
from reliability.fallbacks import ModelRoute, compatible
from serving.batcher import coalesce
from serving.tensor import Deployment, Identifier, TensorBackend


class ManifestDeployment(Deployment):
    # Routing policy must not change the primary model's cache fingerprint.
    fallback: Deployment | None = Field(default=None, exclude=True)


def load_deployments(
    path: Path | None, resources: AsyncExitStack, **options
) -> dict[str, ModelRoute]:
    if path is None:
        return {}

    def load(spec: Deployment) -> TensorBackend:
        backend = TensorBackend.load(
            spec, (path.parent / spec.artifact).resolve(strict=True), **options
        )
        resources.push_async_callback(backend.aclose)
        return backend

    specs = TypeAdapter(dict[Identifier, ManifestDeployment]).validate_json(path.read_bytes())
    routes = {}
    for name, spec in specs.items():
        primary = load(spec)
        spare = load(spec.fallback) if spec.fallback else None
        if spare and not compatible(primary, spare):
            raise ValueError(f"Incompatible fallback for {name}")
        routes[name] = ModelRoute(primary, spare)
    return routes


def request_bucket(request_id: str) -> int:
    """Scale the first 32 random bits of the gateway's UUID4 into [0, 100)."""
    return int(request_id[:8], 16) * 100 // (1 << 32)


@dataclass
class RegistryRouting:
    engine: Engine
    root: Path
    options: dict
    loaded: dict[tuple[str, str], TensorBackend] = field(default_factory=dict, init=False)
    lock: Lock = field(default_factory=Lock, init=False)
    closed: bool = field(default=False, init=False)
    pending: dict = field(default_factory=dict, init=False)

    # Parse once. Each SELECT gets a fresh view without a separate BEGIN and ROLLBACK.
    _query = text("""
        SELECT v.version, v.spec, v.sha256, m.fallback_version, m.revision,
               m.canary ->> 'percent' AS percent, c.version AS candidate,
               c.spec AS trial_spec, c.sha256 AS trial_sha
        FROM registry_models AS m
        LEFT JOIN registry_versions AS v ON v.model = m.name
            AND v.version = COALESCE(CAST(:pin AS text), m.active_version)
            AND (NOT v.archived OR :in_flight)
        LEFT JOIN registry_versions AS c ON c.model = m.name
            AND CAST(:pin AS text) IS NULL AND c.version = m.candidate_version
        WHERE m.name = :model
    """)

    def find(
        self, model: str, version: str | None, *, in_flight: bool = False
    ) -> RowMapping | None:
        params = dict(model=model, pin=version, in_flight=in_flight)
        with self.engine.connect() as conn:
            conn.execution_options(isolation_level="AUTOCOMMIT")
            return conn.execute(self._query, params).mappings().one_or_none()

    async def lookup(
        self, pool, model: str, version: str | None, request_id: str
    ) -> ModelRoute | None:
        loop = asyncio.get_running_loop()

        async def snapshot(_):
            self.options["metrics"].io_calls["registry"] += 1
            return await loop.run_in_executor(pool, self.find, model, version)

        row = await coalesce(self.pending, (model, version), snapshot)
        if row is None:
            return None
        if row["version"] is None:
            if version is None:
                raise APIError(409, "no_active_version", "Model has no active version")
            raise APIError(404, "version_not_found", "Unknown model version")
        spare = row["fallback_version"] if version is None else None
        revision = None
        if row["candidate"] and request_bucket(request_id) < int(row["percent"]):
            revision = row["revision"]
            row = dict(version=row["candidate"], spec=row["trial_spec"], sha256=row["trial_sha"])
        primary = self.loaded.get((model, row["version"]))
        if primary is None:
            try:
                primary = await loop.run_in_executor(pool, self._load, model, row)
            except APIError as exc:
                if revision is None or exc.code not in ("invalid_artifact", "runtime_unavailable"):
                    raise
                await asyncio.to_thread(
                    registry.record_outcome, self.engine, model, revision, row["version"], None
                )
                raise APIError(503, "candidate_unavailable", "Candidate failed to load") from exc
        return ModelRoute(primary, spare, revision)

    def pinned(self, model: str, version: str, *, in_flight: bool = False) -> TensorBackend:
        row = self.find(model, version, in_flight=in_flight)
        if row is None:
            raise APIError(404, "model_not_found", "Unknown model")
        if row["version"] is None:
            raise APIError(404, "version_not_found", "Unknown model version")
        return self._load(model, row)

    def _load(self, model: str, row: Mapping) -> TensorBackend:
        key = (model, row["version"])
        cached = self.loaded.get(key)
        if cached is not None:
            return cached
        with self.lock:
            if self.closed:
                raise APIError(503, "unavailable", "Gateway is shutting down")
            if key not in self.loaded:
                spec = registry.VersionRegistration(
                    version=key[1], sha256=row["sha256"], **row["spec"]
                )
                verify_artifact(self.root, spec)
                try:
                    artifact = self.root / spec.artifact
                    self.loaded[key] = TensorBackend.load(spec, artifact, **self.options)
                except ImportError as exc:
                    raise APIError(503, "runtime_unavailable", "Install the model runtime") from exc
                except Exception as exc:
                    raise APIError(422, "invalid_artifact", "Model warmup failed") from exc
            return self.loaded[key]

    def drain(self) -> list[TensorBackend]:
        with self.lock:
            self.closed = True
            loaded = list(self.loaded.values())
            self.loaded.clear()
            return loaded


async def resolve(request: Request, model: str, version: str | None) -> ModelRoute:
    state = request.app.state
    if not state.ready:
        raise APIError(503, "unavailable", "Gateway is unavailable")
    if state.routing:
        route = await state.routing.lookup(state.lookups, model, version, request.state.request_id)
        if not state.ready:
            raise APIError(503, "unavailable", "Gateway is shutting down")
        if route:
            return route
    route = state.deployments.get(model)
    if route is None:
        raise APIError(404, "model_not_found", "Unknown model")
    if version is None:
        return route
    for backend in (route.primary, route.fallback):
        if backend and version == backend.spec.version:
            return ModelRoute(backend)
    raise APIError(404, "version_not_found", "Unknown model version")


class DeploymentChange(RevisionCheck):
    active_version: Name | None
    fallback_version: Name | None = None
    canary: CanaryPolicy | None = None


class DeploymentState(BaseModel):
    active_version: str | None
    fallback_version: str | None = None
    canary: CanaryPolicy | None = None
    revision: int


deployments = APIRouter(
    route_class=AdminRoute,
    prefix="/v1/models",
    tags=["deployment"],
    responses={s: {"model": Failure} for s in (401, 403, 404, 409, 422, 503)},
)


@deployments.get("/{model}/deployment", response_model_exclude_defaults=True)
def get_deployment(model: Name, request: Request) -> DeploymentState:
    with registry.database(request).connect() as conn:
        row = registry.fetch(
            conn,
            "SELECT active_version, fallback_version, canary, revision "
            "FROM registry_models WHERE name = :m",
            m=model,
        )
    if row is None:
        raise APIError(404, "model_not_found", "Unknown model")
    return DeploymentState(**row)


@deployments.put("/{model}/deployment", response_model_exclude_defaults=True)
def put_deployment(model: Name, body: DeploymentChange, request: Request) -> DeploymentState:
    current = get_deployment(model, request)
    if current.revision != body.expected_revision:
        raise APIError(409, "revision_conflict", "Deployment revision changed")
    active, spare = body.active_version, body.fallback_version
    candidate = body.canary.version if body.canary else None
    if spare and not active:
        raise APIError(422, "invalid_fallback", "A fallback requires an active version")
    if candidate and (
        not active or candidate in (active, spare) or current.active_version not in (None, active)
    ):
        raise APIError(422, "invalid_canary", "Keep the stable version and a distinct candidate")
    if active:
        pinned = request.app.state.routing.pinned
        primary = pinned(model, active)
        if spare and not compatible(primary, pinned(model, spare)):
            raise APIError(422, "invalid_fallback", "Expected a distinct compatible version")
        if candidate and not compatible(primary, pinned(model, candidate)):
            raise APIError(422, "invalid_canary", "Incompatible candidate version")
    previous = (current.active_version, current.fallback_version, current.canary)
    changed = previous != (active, spare, body.canary)
    with registry.database(request).begin() as conn:
        row = registry.fetch(
            conn,
            """
                UPDATE registry_models SET active_version = :v, fallback_version = :f,
                    previous_stable_version = CASE
                        WHEN CAST(:v AS text) IS NULL THEN NULL
                        WHEN active_version IS DISTINCT FROM :v THEN active_version
                        ELSE previous_stable_version END,
                    canary_samples = CASE WHEN :increment = 1 THEN '[]'::jsonb
                                          ELSE canary_samples END,
                    canary = CAST(:canary AS jsonb), revision = revision + :increment
                WHERE name = :m AND revision = :expected
                RETURNING active_version, fallback_version, canary, revision
            """,
            v=active,
            f=spare,
            canary=body.canary.model_dump_json() if body.canary else None,
            increment=int(changed),
            m=model,
            expected=body.expected_revision,
        )
        if row is None:
            raise APIError(409, "revision_conflict", "Deployment revision changed")
    return DeploymentState(**row)


@deployments.get("/{model}/deployment/health")
def get_health(model: Name, request: Request) -> DeploymentHealth:
    with registry.database(request).connect() as conn:
        return registry.read_health(conn, model)


@deployments.post("/{model}/deployment/rollback")
def manual_rollback(model: Name, body: RevisionCheck, request: Request) -> DeploymentHealth:
    current = get_health(model, request)
    if current.revision != body.expected_revision:
        raise APIError(409, "revision_conflict", "Deployment revision changed")
    active = current.active_version
    if active is None:
        raise APIError(409, "no_rollback_target", "No active deployment")
    if current.canary is not None:
        source, target = current.canary.version, active
    else:
        source, target = active, current.previous_stable_version
        if target is None:
            raise APIError(409, "no_rollback_target", "No previous stable version")
        # Do cold loads before locking. The revision check below fences concurrent changes.
        routing = request.app.state.routing
        if not compatible(routing.pinned(model, source), routing.pinned(model, target)):
            raise APIError(409, "no_rollback_target", "Previous version is incompatible")
    with registry.database(request).begin() as conn:
        latest = registry.read_health(conn, model, lock=True)
        record = registry.RollbackRecord(
            revision=current.revision + 1,
            from_version=source,
            to_version=target,
            reason="manual",
            window=latest.window,
        )
        if latest.revision != body.expected_revision or not registry.rollback(conn, model, record):
            raise APIError(409, "revision_conflict", "Deployment revision changed")
        return registry.read_health(conn, model)
