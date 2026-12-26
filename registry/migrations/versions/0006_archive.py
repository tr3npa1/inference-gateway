"""Retire versions without changing their artifact, contract or history."""

from alembic import op

revision = "0006_archive"
down_revision = "0005_canary_health"


def upgrade() -> None:
    op.execute("ALTER TABLE registry_versions ADD COLUMN archived boolean NOT NULL DEFAULT false")


def downgrade() -> None:
    op.execute("ALTER TABLE registry_versions DROP COLUMN archived")
