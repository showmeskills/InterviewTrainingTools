"""Use OpenAI as the sole language model provider.

Revision ID: 0006
Revises: 0005
"""

import sqlalchemy as sa
from alembic import op


revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    configs = sa.table(
        "configs",
        sa.column("key", sa.String),
        sa.column("value", sa.JSON),
    )
    providers = bind.execute(
        sa.select(configs.c.value).where(configs.c.key == "llm.providers")
    ).scalar_one_or_none() or []
    existing = next(
        (provider for provider in providers if provider.get("name") == "openai"),
        {},
    )
    openai_provider = {
        "name": "openai",
        "api_key": existing.get("api_key") or "",
        "model": existing.get("model") or "gpt-4.1-mini",
    }
    bind.execute(
        sa.update(configs)
        .where(configs.c.key == "llm.providers")
        .values(value=[openai_provider])
    )
    bind.execute(
        sa.update(configs)
        .where(configs.c.key == "llm.default")
        .values(value="openai")
    )


def downgrade() -> None:
    # Previous provider credentials are intentionally not restored.
    pass
