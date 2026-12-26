"""Model catalog, deployment changes and rollback under optimistic revision checks."""

import hashlib
import json
import logging
from contextlib import AsyncExitStack
from math import ceil
from os import fstat
from pathlib import Path
from typing import Annotated, Literal, Self

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import Connection, Engine, create_engine, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from api.middleware import AdminRoute, APIError, Failure
from serving.tensor import Deployment, Identifier

Name = Annotated[Identifier, Field(max_length=128)]
Limit = Annotated[int, Query(ge=1, le=100)]


class ModelName(BaseModel, extra="forbid"):
    name: Name


class VersionRegistration(Deployment):
    version: Name
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class VersionRecord(VersionRegistration):
    size_bytes: int


router = APIRouter(
    route_class=AdminRoute,
    prefix="/v1/models",
    tags=["registry"],
    responses={s: {"model": Failure} for s in (401, 403, 404, 409, 422, 503)},
)


def open_registry(url: str, resources: AsyncExitStack) -> Engine:
    engine = create_engine(url, pool_pre_ping=True)
    resources.callback(engine.dispose)
    if (engine.dialect.name, engine.dialect.driver) != ("postgresql", "psycopg"):
        raise ValueError("Use a postgresql+psycopg database URL")
    with engine.connect() as conn:
        conn.execute(
            text("""
            SELECT active_version, fallback_version, revision, canary, candidate_version,
                   canary_samples, previous_stable_version, last_rollback
            FROM registry_models LIMIT 0
        """)
        )
        conn.execute(text("SELECT model, version, archived FROM registry_versions LIMIT 0"))
    return engine


def database(request: Request) -> Engine:
    routing = request.app.state.routing
    if routing is None:
        raise APIError(503, "registry_unavailable", "Model registry is unavailable")
    return routing.engine


def fetch(conn: Connection, sql: str, **params):
    return conn.execute(text(sql), params).mappings().one_or_none()


def verify_artifact(root: Path, record: VersionRegistration) -> int:
    path = record.artifact
    if path.anchor or ".." in path.parts:
        raise APIError(422, "invalid_artifact", "Expected a path relative to the artifact root")
    try:
        base = root.resolve(strict=True)
        source = (base / path).resolve(strict=True)
        if not source.is_relative_to(base) or not source.is_file():
            raise APIError(422, "invalid_artifact", "Expected a file inside the artifact root")
        with source.open("rb") as stream:
            size = fstat(stream.fileno()).st_size
            digest = hashlib.file_digest(stream, "sha256")
    except (OSError, RuntimeError, ValueError) as exc:
        raise APIError(422, "invalid_artifact", "Artifact could not be read") from exc
    if size == 0 or digest.hexdigest() != record.sha256:
        raise APIError(422, "invalid_artifact", "Artifact is empty or its SHA-256 differs")
    return size


@router.post("", status_code=201)
def register_model(body: ModelName, request: Request) -> ModelName:
    with database(request).begin() as conn:
        created = conn.scalar(
            text("""
                INSERT INTO registry_models(name) VALUES (:n)
                ON CONFLICT DO NOTHING RETURNING name
            """),
            {"n": body.name},
        )
        if created is None:
            raise APIError(409, "model_exists", "Model already exists")
    return body


@router.get("")
def list_models(request: Request, after: Name | None = None, limit: Limit = 100) -> list[str]:
    with database(request).connect() as conn:
        rows = conn.scalars(
            text("SELECT name FROM registry_models WHERE name > :after ORDER BY name LIMIT :lim"),
            {"after": after or "", "lim": limit},
        )
        return list(rows)


@router.post("/{model}/versions", status_code=201)
def register_version(model: Name, body: VersionRegistration, request: Request) -> VersionRecord:
    engine = database(request)
    size = verify_artifact(request.app.state.settings.artifact_root, body)
    config = body.model_dump_json(exclude={"version", "sha256"})
    try:
        with engine.begin() as conn:
            created = conn.scalar(
                text("""
                    INSERT INTO registry_versions(model, version, spec, sha256, size_bytes)
                    VALUES (:m, :v, CAST(:spec AS jsonb), :sha, :size)
                    ON CONFLICT (model, version) DO NOTHING RETURNING version
                """),
                dict(m=model, v=body.version, spec=config, sha=body.sha256, size=size),
            )
            if created is None:
                raise APIError(409, "version_exists", "Model version already exists")
    except IntegrityError as exc:
        if exc.orig.sqlstate == "23503":
            raise APIError(404, "model_not_found", "Unknown model") from exc
        raise
    return VersionRecord(**body.model_dump(), size_bytes=size)


@router.get("/{model}/versions")
def list_versions(
    model: Name,
    request: Request,
    after: Name | None = None,
    limit: Limit = 100,
    archived: bool = False,
) -> list[str]:
    with database(request).connect() as conn:
        if conn.scalar(text("SELECT 1 FROM registry_models WHERE name = :m"), {"m": model}) is None:
            raise APIError(404, "model_not_found", "Unknown model")
        rows = conn.scalars(
            text("""
                SELECT version FROM registry_versions
                WHERE model = :m AND archived = :archived AND version > :after
                ORDER BY version LIMIT :lim
            """),
            {"m": model, "after": after or "", "lim": limit, "archived": archived},
        )
        return list(rows)


@router.get("/{model}/versions/{version}")
def get_version(model: Name, version: Name, request: Request) -> VersionRecord:
    with database(request).connect() as conn:
        row = fetch(
            conn,
            "SELECT spec, sha256, size_bytes FROM registry_versions "
            "WHERE model = :model AND version = :version",
            model=model,
            version=version,
        )
    if row is None:
        raise APIError(404, "version_not_found", "Unknown model version")
    return VersionRecord(
        version=version, **row["spec"], sha256=row["sha256"], size_bytes=row["size_bytes"]
    )


@router.get("/{model}/versions/{version}/compare/{other}")
def compare_versions(model: Name, version: Name, other: Name, request: Request) -> dict:
    left, right = (get_version(model, v, request).model_dump(mode="json") for v in (version, other))
    return {key: [value, right[key]] for key, value in left.items() if value != right[key]}


class RevisionCheck(BaseModel, extra="forbid"):
    expected_revision: Annotated[int, Field(strict=True, ge=0)]


class ArchiveChange(RevisionCheck):
    archived: bool = Field(strict=True)


@router.put("/{model}/versions/{version}/archive")
def archive_version(model: Name, version: Name, body: ArchiveChange, request: Request) -> dict:
    # Serialize with deployment edits and fence any concurrent cold load by revision.
    with database(request).begin() as conn:
        row = fetch(
            conn,
            """
            SELECT m.revision, v.archived,
                   v.version IN (m.active_version, m.fallback_version, m.candidate_version,
                                 m.previous_stable_version) AS in_use
            FROM registry_models m JOIN registry_versions v ON m.name = v.model
            WHERE m.name = :m AND v.version = :v FOR UPDATE OF m, v
        """,
            m=model,
            v=version,
        )
        if row is None:
            raise APIError(404, "version_not_found", "Unknown model version")
        revision = row["revision"]
        if revision != body.expected_revision:
            raise APIError(409, "revision_conflict", "Deployment revision changed")
        if body.archived and row["in_use"]:
            raise APIError(409, "version_in_use", "Version is a serving or rollback target")
        if row["archived"] != body.archived:
            conn.execute(
                text("UPDATE registry_versions SET archived=:a WHERE model=:m AND version=:v"),
                dict(a=body.archived, m=model, v=version),
            )
            conn.execute(
                text("UPDATE registry_models SET revision=revision+1 WHERE name=:m"), {"m": model}
            )
            revision += 1
    return {"version": version, "archived": body.archived, "revision": revision}


class CanaryPolicy(BaseModel, extra="forbid", frozen=True):
    version: Name
    percent: int = Field(strict=True, ge=1, le=100)
    window_size: int = Field(default=100, strict=True, ge=2, le=1000)
    min_samples: int = Field(default=20, strict=True, ge=2)
    max_error_percent: float = Field(default=10.0, strict=True, ge=0, le=100, allow_inf_nan=False)
    stable_error_percent: float | None = Field(
        default=None, strict=True, ge=0, le=100, allow_inf_nan=False
    )
    max_p95_ms: float | None = Field(default=None, strict=True, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_window(self) -> Self:
        if self.min_samples > self.window_size:
            raise ValueError("Minimum sample count exceeds the evaluation window")
        return self


class WindowSummary(BaseModel):
    samples: int
    failures: int
    error_percent: float
    p95_ms: float | None


class RollbackRecord(BaseModel):
    revision: int
    from_version: str
    to_version: str
    reason: Literal["error_rate", "latency", "manual"]
    window: WindowSummary


class DeploymentHealth(BaseModel):
    active_version: str | None
    previous_stable_version: str | None
    revision: int
    canary: CanaryPolicy | None
    window: WindowSummary
    last_rollback: RollbackRecord | None


def summarize(samples: list[float | None]) -> WindowSummary:
    """A null marks a failed candidate request. Successful values are milliseconds."""
    successes = sorted(value for value in samples if value is not None)
    failures = len(samples) - len(successes)
    return WindowSummary(
        samples=len(samples),
        failures=failures,
        error_percent=100 * failures / len(samples) if samples else 0,
        p95_ms=successes[ceil(0.95 * len(successes)) - 1] if successes else None,
    )


def evaluate(
    policy: CanaryPolicy, samples: list[float | None]
) -> Literal["error_rate", "latency"] | None:
    if len(samples) < policy.min_samples:
        return None
    summary = summarize(samples)
    baseline = policy.stable_error_percent
    regression = baseline is not None and summary.error_percent >= baseline + 2
    if summary.failures >= 2 and (regression or summary.error_percent > policy.max_error_percent):
        return "error_rate"
    limit = policy.max_p95_ms
    if (
        limit is not None
        and summary.samples - summary.failures >= policy.min_samples
        and summary.p95_ms is not None
        and summary.p95_ms > limit
        and sum(value is not None and value > limit for value in samples) >= 2
    ):
        return "latency"
    return None


def rollback(conn: Connection, model: str, record: RollbackRecord) -> bool:
    """Stopping a split preserves the spare and history. Restoring a stable consumes both."""
    sql = """
        UPDATE registry_models SET active_version = :target, canary = NULL,
            canary_samples = '[]'::jsonb, last_rollback = CAST(:record AS jsonb),
            fallback_version = CASE WHEN canary IS NOT NULL THEN fallback_version END,
            previous_stable_version = CASE WHEN canary IS NOT NULL THEN previous_stable_version END,
            revision = revision + 1
        WHERE name = :model AND revision = :expected
    """
    params = dict(
        model=model,
        expected=record.revision - 1,
        target=record.to_version,
        record=record.model_dump_json(),
    )
    result = conn.execute(text(sql), params)
    return result.rowcount == 1


def record_outcome(
    engine: Engine, model: str, revision: int, version: str, elapsed_ms: float | None
) -> None:
    """Serialize reports across workers. Ignore outcomes for a replaced policy."""
    try:
        with engine.begin() as conn:
            conn.execute(text("SET LOCAL lock_timeout = '250ms'"))
            row = fetch(
                conn,
                """
                SELECT active_version, canary, canary_samples FROM registry_models
                WHERE name=:model AND revision=:revision AND candidate_version=:version
                FOR UPDATE
            """,
                model=model,
                revision=revision,
                version=version,
            )
            if row is None:
                return
            policy = CanaryPolicy.model_validate(row["canary"])
            samples = [*row["canary_samples"], elapsed_ms][-policy.window_size :]
            reason = evaluate(policy, samples)
            if reason:
                record = RollbackRecord(
                    revision=revision + 1,
                    from_version=version,
                    to_version=row["active_version"],
                    reason=reason,
                    window=summarize(samples),
                )
                rollback(conn, model, record)
            else:
                conn.execute(
                    text("""
                    UPDATE registry_models SET canary_samples=CAST(:samples AS jsonb)
                    WHERE name=:model AND revision=:revision
                """),
                    dict(model=model, revision=revision, samples=json.dumps(samples)),
                )
    except SQLAlchemyError:
        # Reporting is best effort. SQL parameters must stay out of logs.
        logging.getLogger(__name__).warning("Could not record candidate outcome for %s", model)


def read_health(conn: Connection, model: str, *, lock: bool = False) -> DeploymentHealth:
    query = """
        SELECT active_version, previous_stable_version, revision, canary,
               canary_samples, last_rollback
        FROM registry_models WHERE name=:model
    """
    row = fetch(conn, query + (" FOR UPDATE" if lock else ""), model=model)
    if row is None:
        raise APIError(404, "model_not_found", "Unknown model")
    fields = dict(row)
    samples = fields.pop("canary_samples")
    return DeploymentHealth(window=summarize(samples), **fields)
