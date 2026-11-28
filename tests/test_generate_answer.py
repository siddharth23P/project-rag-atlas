"""Unit tests for grounded answer generation (mocked OpenAI)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from rag.eval.generate import (
    DEFAULT_MAX_CONTEXT_CHARS,
    generate_answer_from_contexts,
    prepare_generation_contexts,
)


def test_empty_question_or_contexts_skips_api(monkeypatch: pytest.MonkeyPatch) -> None:
    boom = MagicMock(side_effect=AssertionError("OpenAI should not be constructed"))
    monkeypatch.setattr("rag.eval.generate.OpenAI", boom)

    assert generate_answer_from_contexts("", ["ctx"], api_key="sk", model="m") == ""
    assert generate_answer_from_contexts("q?", [], api_key="sk", model="m") == ""
    assert generate_answer_from_contexts("q?", ["  "], api_key="sk", model="m") == ""
    boom.assert_not_called()


def test_prepare_truncates_with_marker() -> None:
    huge = "x" * (DEFAULT_MAX_CONTEXT_CHARS + 500)
    prepared = prepare_generation_contexts([huge], max_context_chars=100)
    assert len(prepared) == 1
    assert prepared[0].endswith("[context truncated]")
    assert len(prepared[0]) == 100 + len("\n\n[context truncated]")


def test_generate_payload_includes_truncate_marker(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    class _FakeCompletions:
        def create(self, **kwargs):  # noqa: ANN003
            captured["messages"] = kwargs["messages"]
            msg = MagicMock()
            msg.content = "  grounded  "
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

    huge = "y" * 500
    out = generate_answer_from_contexts(
        "What is attention?",
        [huge],
        api_key="sk-test",
        model="gpt-test",
        max_context_chars=50,
    )
    assert out == "grounded"
    user = captured["messages"][-1]["content"]
    assert "[context truncated]" in user
    # Stable system prefix first (prompt-cache friendly)
    assert captured["messages"][0]["role"] == "system"


def test_reuse_passed_client(monkeypatch: pytest.MonkeyPatch) -> None:
    constructed: list[object] = []

    class _FakeCompletions:
        def create(self, **kwargs):  # noqa: ANN003
            msg = MagicMock()
            msg.content = "ok"
            choice = MagicMock()
            choice.message = msg
            resp = MagicMock()
            resp.choices = [choice]
            return resp

    class _FakeClient:
        def __init__(self, *a, **k) -> None:  # noqa: ANN002, ANN003
            constructed.append(self)
            self.chat = MagicMock()
            self.chat.completions = _FakeCompletions()

    monkeypatch.setattr("rag.eval.generate.OpenAI", _FakeClient)
    shared = _FakeClient()
    assert len(constructed) == 1

    generate_answer_from_contexts(
        "q?", ["ctx"], api_key="sk", model="m", client=shared  # type: ignore[arg-type]
    )
    generate_answer_from_contexts(
        "q2?", ["ctx2"], api_key="sk", model="m", client=shared  # type: ignore[arg-type]
    )
    # No additional OpenAI() construction beyond the shared fixture.
    assert len(constructed) == 1
