from os import environ
from pathlib import Path

from pydantic import BaseModel, Field


class Settings(BaseModel):
    database_url: str | None = Field(default=None, validation_alias="GATEWAY_DATABASE_URL")
    artifact_root: Path = Field(default=Path("artifacts"), validation_alias="GATEWAY_ARTIFACT_ROOT")
    docs_enabled: bool = Field(default=True, validation_alias="GATEWAY_DOCS_ENABLED")
    manifest: Path | None = Field(default=None, validation_alias="GATEWAY_MODEL_MANIFEST")
    batch_window_ms: float = Field(
        default=0, ge=0, allow_inf_nan=False, validation_alias="GATEWAY_BATCH_WINDOW_MS"
    )
    queue_batches: int | None = Field(default=None, gt=0, validation_alias="GATEWAY_QUEUE_BATCHES")
    timeout_seconds: float = Field(
        default=30.0, gt=0, allow_inf_nan=False, validation_alias="GATEWAY_TIMEOUT_SECONDS"
    )
    redis_url: str | None = Field(default=None, validation_alias="GATEWAY_REDIS_URL", repr=False)
    access_file: Path | None = Field(default=None, validation_alias="GATEWAY_ACCESS_FILE")
    allow_anonymous: bool = Field(default=False, validation_alias="GATEWAY_ALLOW_ANONYMOUS")
    limit_namespace: str = Field(
        default="default", min_length=1, validation_alias="GATEWAY_LIMIT_NAMESPACE"
    )
    cache_namespace: str = Field(
        default="default", min_length=1, validation_alias="GATEWAY_CACHE_NAMESPACE"
    )

    @classmethod
    def from_env(cls) -> "Settings":
        return cls.model_validate(environ)
