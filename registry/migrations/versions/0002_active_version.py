"""Persist each model's default serving version."""

from alembic import op

revision = "0002_active_version"
down_revision = "0001_model_registry"


def upgrade() -> None:
    op.execute("""
        ALTER TABLE registry_models
        ADD COLUMN active_version text,
        ADD COLUMN revision bigint NOT NULL DEFAULT 0,
        ADD CONSTRAINT active_version_fk FOREIGN KEY (name, active_version)
        REFERENCES registry_versions (model, version)
    """)


def downgrade() -> None:
    op.execute("""
        ALTER TABLE registry_models
        DROP CONSTRAINT active_version_fk,
        DROP COLUMN active_version,
        DROP COLUMN revision
    """)
