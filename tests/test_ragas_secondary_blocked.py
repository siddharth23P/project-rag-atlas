"""RAGAS secondary blocked paths — never invent means when judge cannot run."""

from __future__ import annotations

import builtins
import sys
from typing import Any

import pytest

from rag.eval.ragas_secondary import run_ragas_context_metrics


def _sample(qid: str = "q1") -> dict[str, Any]:
    return {
        "question_id": qid,
        "user_input": "What is attention?",
        "retrieved_contexts": ["ctx"],
        "reference": "Attention is …",
        "response": "ans",
    }


def test_empty_api_key_blocks() -> None:
    result = run_ragas_context_metrics([_sample()], judge_model="gpt-4.1-mini", api_key="")
    assert result.enabled is False
    assert result.blocked is not None
    assert "OPENAI_API_KEY" in result.blocked
    assert result.mean_context_recall is None
    assert result.mean_context_precision is None
    assert result.mean_faithfulness is None
    assert result.per_question == []


def test_import_error_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def _fake_import(name: str, *args: Any, **kwargs: Any):
        if name.startswith("ragas") or name == "openai":
            raise ImportError("mocked missing ragas")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    # Ensure cached modules don't short-circuit.
    for mod in list(sys.modules):
        if mod == "openai" or mod.startswith("ragas"):
            monkeypatch.delitem(sys.modules, mod, raising=False)

    result = run_ragas_context_metrics(
        [_sample()],
        judge_model="gpt-4.1-mini",
        api_key="sk-test",
    )
    assert result.enabled is False
    assert result.blocked is not None
    assert "import failed" in result.blocked
    assert result.mean_context_recall is None
    assert result.mean_context_precision is None


def test_per_question_exception_recorded_without_abort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Boom:
        def score(self, **kwargs: Any) -> float:
            raise RuntimeError("judge down")

    class _FakeOpenAI:
        def __init__(self, *a: Any, **k: Any) -> None:
            pass

    monkeypatch.setitem(sys.modules, "openai", type(sys)("openai"))
    sys.modules["openai"].OpenAI = _FakeOpenAI  # type: ignore[attr-defined]
    sys.modules["openai"].AsyncOpenAI = _FakeOpenAI  # type: ignore[attr-defined]

    ragas_llms = type(sys)("ragas.llms")
    ragas_llms.llm_factory = lambda *a, **k: object()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ragas", type(sys)("ragas"))
    monkeypatch.setitem(sys.modules, "ragas.llms", ragas_llms)

    ragas_emb = type(sys)("ragas.embeddings")
    ragas_emb.OpenAIEmbeddings = lambda **k: object()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ragas.embeddings", ragas_emb)

    collections = type(sys)("ragas.metrics.collections")
    collections.ContextRecall = lambda llm=None: _Boom()  # type: ignore[attr-defined]
    collections.ContextPrecisionWithReference = lambda llm=None: _Boom()  # type: ignore[attr-defined]
    collections.Faithfulness = lambda llm=None: _Boom()  # type: ignore[attr-defined]
    collections.AnswerRelevancy = lambda llm=None, embeddings=None: _Boom()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ragas.metrics", type(sys)("ragas.metrics"))
    monkeypatch.setitem(sys.modules, "ragas.metrics.collections", collections)

    result = run_ragas_context_metrics(
        [_sample("q1"), _sample("q2")],
        judge_model="gpt-4.1-mini",
        api_key="sk-test",
    )
    assert len(result.per_question) == 2
    assert all(q.error for q in result.per_question)
    assert result.n_errors == 2
    # All failed → secondary blocked, means cleared (no fake aggregate).
    assert result.blocked is not None
    assert "all 2 questions failed" in result.blocked
    assert result.mean_context_recall is None
    assert result.mean_context_precision is None
    assert result.mean_faithfulness is None
    assert result.mean_answer_relevancy is None
