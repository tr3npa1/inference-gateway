"""PostgreSQL catalog for models and verified, immutable artifact versions."""

import hashlib
import json
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError

from inference_gateway.api import AdminRoute, APIError, Failure
from inference_gateway.deployments import Deployment
from inference_gateway.serving import Identifier

Name = Annotated[Identifier, Field(max_length=128)]
Limit = Annotated[int, Query(ge=1, le=100)]


class ModelName(BaseModel):
    model_config = ConfigDict(extra="forbid")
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


def database(request: Request) -> Engine:
    engine = request.app.state.registry_engine
    if engine is None:
        raise APIError(503, "registry_unavailable", "Model registry is unavailable")
    return engine


def verify_artifact(root: Path, record: VersionRegistration) -> int:
    path = record.artifact
    if path.anchor or ".." in path.parts:
        raise APIError(422, "invalid_artifact", "Expected a path relative to the artifact root")
    try:
        base = root.resolve(strict=True)
        source = (base / path).resolve(strict=True)
        if not source.is_relative_to(base) or not source.is_file():
            raise APIError(422, "invalid_artifact", "Expected a file inside the artifact root")
        digest = hashlib.sha256()
        size = 0
        with source.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
                size += len(chunk)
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
    config = body.model_dump(mode="json", exclude={"version", "sha256"})
    try:
        with engine.begin() as conn:
            created = conn.scalar(
                text("""
                    INSERT INTO registry_versions(model, version, spec, sha256, size_bytes)
                    VALUES (:m, :v, CAST(:spec AS jsonb), :sha, :size)
                    ON CONFLICT (model, version) DO NOTHING RETURNING version
                """),
                {
                    "m": model,
                    "v": body.version,
                    "spec": json.dumps(config),
                    "sha": body.sha256,
                    "size": size,
                },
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
    model: Name, request: Request, after: Name | None = None, limit: Limit = 100
) -> list[str]:
    with database(request).connect() as conn:
        if conn.scalar(text("SELECT 1 FROM registry_models WHERE name = :m"), {"m": model}) is None:
            raise APIError(404, "model_not_found", "Unknown model")
        rows = conn.scalars(
            text("""
                SELECT version FROM registry_versions WHERE model = :m AND version > :after
                ORDER BY version LIMIT :lim
            """),
            {"m": model, "after": after or "", "lim": limit},
        )
        return list(rows)


@router.get("/{model}/versions/{version}")
def get_version(model: Name, version: Name, request: Request) -> VersionRecord:
    with database(request).connect() as conn:
        result = conn.execute(
            text("""
                SELECT spec, sha256, size_bytes FROM registry_versions
                WHERE model = :m AND version = :v
            """),
            {"m": model, "v": version},
        )
        row = result.mappings().one_or_none()
    if row is None:
        raise APIError(404, "version_not_found", "Unknown model version")
    return VersionRecord(
        version=version, **row["spec"], sha256=row["sha256"], size_bytes=row["size_bytes"]
    )
