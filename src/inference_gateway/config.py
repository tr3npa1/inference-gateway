from os import environ
from pathlib import Path

from pydantic import BaseModel, Field


class Settings(BaseModel):
    database_url: str | None = Field(default=None, validation_alias="GATEWAY_DATABASE_URL")
    artifact_root: Path = Field(default=Path("artifacts"), validation_alias="GATEWAY_ARTIFACT_ROOT")
    docs_enabled: bool = Field(default=True, validation_alias="GATEWAY_DOCS_ENABLED")
    manifest: Path | None = Field(default=None, validation_alias="GATEWAY_MODEL_MANIFEST")
    timeout_seconds: float = Field(
        default=30.0, gt=0, allow_inf_nan=False, validation_alias="GATEWAY_TIMEOUT_SECONDS"
    )

    @classmethod
    def from_env(cls) -> "Settings":
        return cls.model_validate(environ)
