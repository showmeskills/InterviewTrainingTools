"""OpenAI provider streams answer chunks and closes the HTTP stream."""

import sys
from types import SimpleNamespace

from app.llm import OpenAIProvider


def test_openai_provider_streams_and_closes(monkeypatch):
    calls = []
    closed = []

    class FakeStream:
        def __iter__(self):
            for content in (None, "第一段", "第二段"):
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content=content))]
                )

        def close(self):
            closed.append(True)

    def create(**kwargs):
        calls.append(kwargs)
        return FakeStream()

    class FakeOpenAI:
        def __init__(self, **kwargs):
            assert kwargs["api_key"] == "test-key"
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    provider = OpenAIProvider({"api_key": "test-key", "model": "gpt-4.1-mini"})

    assert list(provider.ask_stream("问题", "提示")) == ["第一段", "第二段"]
    assert calls[0]["stream"] is True
    assert calls[0]["model"] == "gpt-4.1-mini"
    assert closed == [True]


def test_openai_provider_closes_stream_when_cancelled(monkeypatch):
    closed = []

    class FakeStream:
        def __iter__(self):
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="第一段"))]
            )
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="第二段"))]
            )

        def close(self):
            closed.append(True)

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: FakeStream())
            )

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    provider = OpenAIProvider({"api_key": "test-key", "model": "gpt-4.1-mini"})

    chunks = provider.ask_stream("问题")
    assert next(chunks) == "第一段"
    chunks.close()
    assert closed == [True]
