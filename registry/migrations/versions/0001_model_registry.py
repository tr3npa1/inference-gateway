"""Create the model catalog and its version history."""

from alembic import op

revision = "0001_model_registry"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE registry_models (
            name text PRIMARY KEY
        )
    """)
    op.execute("""
        CREATE TABLE registry_versions (
            model text NOT NULL REFERENCES registry_models(name),
            version text NOT NULL,
            spec jsonb NOT NULL,
            sha256 text NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
            size_bytes bigint NOT NULL CHECK (size_bytes > 0),
            PRIMARY KEY (model, version)
        )
    """)


def downgrade() -> None:
    op.drop_table("registry_versions")
    op.drop_table("registry_models")
