"""Tests for cache-friendly chat message layout."""

from __future__ import annotations

from rag.openai_cache import (
    EVAL_GENERATE_PROTOCOL,
    cacheable_chat_messages,
    prompt_cache_enabled,
)
from rag.eval.generate import SYSTEM, build_generate_messages, generate_answers_batch


def test_cacheable_messages_stable_prefix_first(monkeypatch) -> None:
    from rag.config.settings import get_settings

    monkeypatch.setenv("OPENAI_PROMPT_CACHE", "1")
    get_settings.cache_clear()
    assert prompt_cache_enabled() is True
    msgs = cacheable_chat_messages(system="SYS", user="variable question")
    assert msgs[0] == {"role": "system", "content": "SYS"}
    assert msgs[1]["role"] == "system"
    assert EVAL_GENERATE_PROTOCOL in msgs[1]["content"]
    assert msgs[2] == {"role": "user", "content": "variable question"}
    get_settings.cache_clear()


def test_cacheable_messages_can_disable_protocol(monkeypatch) -> None:
    from rag.config.settings import get_settings

    monkeypatch.setenv("OPENAI_PROMPT_CACHE", "0")
    get_settings.cache_clear()
    msgs = cacheable_chat_messages(system="SYS", user="q")
    assert len(msgs) == 2
    assert msgs[0]["content"] == "SYS"
    assert msgs[1]["content"] == "q"
    get_settings.cache_clear()


def test_build_generate_messages_puts_variable_last() -> None:
    msgs = build_generate_messages("What is attention?", ["ctx A", "ctx B"])
    assert msgs is not None
    assert msgs[0]["content"] == SYSTEM
    assert msgs[-1]["role"] == "user"
    assert "What is attention?" in msgs[-1]["content"]
    assert "ctx A" in msgs[-1]["content"]


def test_generate_answers_batch_sync_path(monkeypatch) -> None:
    """Below min / batch off → sync create with shared client."""
    from unittest.mock import MagicMock

    from rag.config.settings import get_settings

    monkeypatch.setenv("OPENAI_USE_BATCH", "0")
    get_settings.cache_clear()

    calls: list[dict] = []

    class _FakeCompletions:
        def create(self, **kwargs):  # noqa: ANN003
            calls.append(kwargs)
            msg = MagicMock()
            msg.content = f"ans-{len(calls)}"
            choice = MagicMock()
            choice.message = msg
            resp = MagicMock()
            resp.choices = [choice]
            return resp

    class _FakeClient:
        def __init__(self, *a, **k) -> None:  # noqa: ANN002, ANN003
            self.chat = MagicMock()
            self.chat.completions = _FakeCompletions()

    monkeypatch.setattr("rag.eval.generate.OpenAI", _FakeClient)

    out = generate_answers_batch(
        [
            {"custom_id": "q1", "question": "Q1?", "contexts": ["c1"]},
            {"custom_id": "q2", "question": "Q2?", "contexts": ["c2"]},
        ],
        api_key="sk-test",
        model="gpt-test",
        use_batch=False,
    )
    assert out["q1"] == "ans-1"
    assert out["q2"] == "ans-2"
    # Stable system first on every call
    assert calls[0]["messages"][0]["content"] == SYSTEM
    get_settings.cache_clear()
