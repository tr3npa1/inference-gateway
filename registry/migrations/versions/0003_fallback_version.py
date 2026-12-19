"""Allow one optional fallback version of the same registered model."""

from alembic import op

revision = "0003_fallback_version"
down_revision = "0002_active_version"


def upgrade() -> None:
    op.execute("""
        ALTER TABLE registry_models
        ADD COLUMN fallback_version text,
        ADD CONSTRAINT fallback_version_fk FOREIGN KEY (name, fallback_version)
            REFERENCES registry_versions (model, version),
        ADD CONSTRAINT distinct_fallback CHECK (
            fallback_version IS NULL OR
            (active_version IS NOT NULL AND active_version <> fallback_version)
        )
    """)


def downgrade() -> None:
    op.execute("ALTER TABLE registry_models DROP COLUMN fallback_version")
