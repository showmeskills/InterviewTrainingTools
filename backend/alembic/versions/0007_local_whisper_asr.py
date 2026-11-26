"""Configure local Whisper speech recognition.

Revision ID: 0007
Revises: 0006
"""

import sqlalchemy as sa
from alembic import op


revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    configs = sa.table(
        "configs",
        sa.column("key", sa.String),
        sa.column("value", sa.JSON),
    )
    exists = bind.execute(
        sa.select(configs.c.key).where(configs.c.key == "asr.whisper")
    ).scalar_one_or_none()
    if exists is None:
        bind.execute(
            configs.insert().values(
                key="asr.whisper", value={"model": "base", "language": "zh"}
            )
        )

    old_value = bind.execute(
        sa.select(configs.c.value).where(configs.c.key == "asr.volcengine")
    ).scalar_one_or_none()
    if old_value == {}:
        bind.execute(
            configs.delete().where(configs.c.key == "asr.volcengine")
        )


def downgrade() -> None:
    # Keep local settings and any pre-existing vendor credentials intact.
    pass
