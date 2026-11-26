"""Existing deployments keep an OpenAI key while dropping other providers."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import sqlalchemy as sa


def test_openai_migration_preserves_openai_key(monkeypatch):
    path = Path(__file__).parents[1] / "alembic/versions/0006_openai_only.py"
    spec = importlib.util.spec_from_file_location("openai_only_migration", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    engine = sa.create_engine("sqlite:///:memory:")
    configs = sa.Table(
        "configs", sa.MetaData(),
        sa.Column("key", sa.String(64), primary_key=True),
        sa.Column("value", sa.JSON, nullable=False),
    )
    configs.create(engine)
    with engine.begin() as conn:
        conn.execute(configs.insert(), [
            {"key": "llm.providers", "value": [
                {"name": "deepseek", "api_key": "old-secret", "model": "deepseek-chat"},
                {"name": "openai", "api_key": "openai-secret", "model": "gpt-4.1-mini"},
            ]},
            {"key": "llm.default", "value": "deepseek"},
        ])
        monkeypatch.setattr(module, "op", SimpleNamespace(get_bind=lambda: conn))
        module.upgrade()
        values = dict(conn.execute(sa.select(configs.c.key, configs.c.value)).all())

    assert values["llm.default"] == "openai"
    assert values["llm.providers"] == [
        {"name": "openai", "api_key": "openai-secret", "model": "gpt-4.1-mini"}
    ]


def test_openai_migration_creates_editable_template(monkeypatch):
    path = Path(__file__).parents[1] / "alembic/versions/0006_openai_only.py"
    spec = importlib.util.spec_from_file_location("openai_only_migration", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    engine = sa.create_engine("sqlite:///:memory:")
    configs = sa.Table(
        "configs", sa.MetaData(),
        sa.Column("key", sa.String(64), primary_key=True),
        sa.Column("value", sa.JSON, nullable=False),
    )
    configs.create(engine)
    with engine.begin() as conn:
        conn.execute(configs.insert(), [
            {"key": "llm.providers", "value": []},
            {"key": "llm.default", "value": "deepseek"},
        ])
        monkeypatch.setattr(module, "op", SimpleNamespace(get_bind=lambda: conn))
        module.upgrade()
        values = dict(conn.execute(sa.select(configs.c.key, configs.c.value)).all())

    assert values["llm.default"] == "openai"
    assert values["llm.providers"] == [
        {"name": "openai", "api_key": "", "model": "gpt-4.1-mini"}
    ]
