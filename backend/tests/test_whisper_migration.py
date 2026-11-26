"""升级现有安装时，本地 ASR 配置应出现在管理后台。"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import sqlalchemy as sa


def test_whisper_migration_adds_local_config_and_removes_empty_vendor_config(monkeypatch):
    path = Path(__file__).parents[1] / "alembic/versions/0007_local_whisper_asr.py"
    spec = importlib.util.spec_from_file_location("local_whisper_migration", path)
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
        conn.execute(configs.insert(), {"key": "asr.volcengine", "value": {}})
        monkeypatch.setattr(module, "op", SimpleNamespace(get_bind=lambda: conn))
        module.upgrade()
        values = dict(conn.execute(sa.select(configs.c.key, configs.c.value)).all())

    assert values == {"asr.whisper": {"model": "base", "language": "zh"}}
