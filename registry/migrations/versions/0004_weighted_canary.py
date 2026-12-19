"""Add an optional, version-checked canary to each deployment."""

from alembic import op

revision = "0004_weighted_canary"
down_revision = "0003_fallback_version"


def upgrade() -> None:
    op.execute("""
        ALTER TABLE registry_models
        ADD COLUMN canary jsonb,
        ADD COLUMN candidate_version text GENERATED ALWAYS AS (canary ->> 'version') STORED,
        ADD CONSTRAINT candidate_fk FOREIGN KEY (name, candidate_version)
            REFERENCES registry_versions (model, version),
        ADD CONSTRAINT valid_canary CHECK (
            canary IS NULL OR (
                active_version IS NOT NULL AND candidate_version IS NOT NULL
                AND candidate_version <> active_version
                AND candidate_version IS DISTINCT FROM fallback_version
                AND (canary ->> 'percent') IS NOT NULL
                AND (canary ->> 'percent')::integer BETWEEN 1 AND 100
            )
        )
    """)


def downgrade() -> None:
    op.execute("""
        ALTER TABLE registry_models DROP COLUMN candidate_version, DROP COLUMN canary
    """)
