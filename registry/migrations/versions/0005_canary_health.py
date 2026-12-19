"""Keep a bounded health window and the last rollback with the model."""

from alembic import op

revision = "0005_canary_health"
down_revision = "0004_weighted_canary"


def upgrade() -> None:
    op.execute("""
        ALTER TABLE registry_models
        ADD COLUMN canary_samples jsonb NOT NULL DEFAULT '[]'::jsonb,
        ADD COLUMN previous_stable_version text,
        ADD COLUMN last_rollback jsonb,
        ADD CONSTRAINT bounded_canary_samples CHECK (
            jsonb_typeof(canary_samples) = 'array'
            AND jsonb_array_length(canary_samples) <= 1000
            AND (canary IS NOT NULL OR canary_samples = '[]'::jsonb)
        )
    """)


def downgrade() -> None:
    op.execute("""
        ALTER TABLE registry_models DROP COLUMN canary_samples,
            DROP COLUMN previous_stable_version, DROP COLUMN last_rollback
    """)
