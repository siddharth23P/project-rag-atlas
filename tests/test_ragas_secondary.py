"""RAGAS secondary metrics — blocked paths, NaN mapping, means (no live judge)."""

from __future__ import annotations

import math
import sys
from typing import Any

import pytest

from rag.eval import ragas_secondary as ragas_mod
from rag.eval.ragas_secondary import (
    RagasQuestionScores,
    _finite_or_none,
    _mean,
    run_ragas_context_metrics,
    run_ragas_metrics,
)


def _sample(qid: str = "q1", *, response: str = "ans") -> dict[str, Any]:
    return {
        "question_id": qid,
        "user_input": "What is attention?",
        "retrieved_contexts": ["ctx"],
        "reference": "Attention is …",
        "response": response,
    }


def test_blank_api_key_blocks_no_fake_scores() -> None:
    result = run_ragas_metrics([_sample()], judge_model="gpt-4.1-mini", api_key="")
    assert result.enabled is False
    assert result.blocked is not None
    assert "OPENAI_API_KEY" in result.blocked
    assert result.mean_faithfulness is None
    assert result.mean_answer_relevancy is None
    assert result.per_question == []


def test_alias_matches_renamed_entry() -> None:
    assert run_ragas_context_metrics is run_ragas_metrics


def test_empty_response_skips_generation_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Ok:
        def score(self, **kwargs: Any) -> float:
            return 0.5

    class _ShouldNotRun:
        def score(self, **kwargs: Any) -> float:
            raise AssertionError("gen metrics must be skipped for empty response")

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
    collections.ContextRecall = lambda llm=None: _Ok()  # type: ignore[attr-defined]
    collections.ContextPrecisionWithReference = lambda llm=None: _Ok()  # type: ignore[attr-defined]
    collections.Faithfulness = lambda llm=None: _ShouldNotRun()  # type: ignore[attr-defined]
    collections.AnswerRelevancy = lambda llm=None, embeddings=None: _ShouldNotRun()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ragas.metrics", type(sys)("ragas.metrics"))
    monkeypatch.setitem(sys.modules, "ragas.metrics.collections", collections)

    result = run_ragas_metrics(
        [_sample(response="")],
        judge_model="gpt-4.1-mini",
        api_key="sk-test",
        include_generation_metrics=True,
    )
    assert len(result.per_question) == 1
    row = result.per_question[0]
    assert row.faithfulness is None
    assert row.answer_relevancy is None
    assert row.error is not None
    assert "empty response" in row.error
    assert row.context_recall == pytest.approx(0.5)


def test_finite_or_none_maps_nan_inf() -> None:
    assert _finite_or_none(0.75) == pytest.approx(0.75)
    assert _finite_or_none(float("nan")) is None
    assert _finite_or_none(float("inf")) is None
    assert _finite_or_none("nope") is None
    assert math.isnan(float("nan"))


def test_mean_skips_none() -> None:
    assert _mean([None, None]) is None
    assert _mean([1.0, None, 0.5]) == pytest.approx(0.75)
    rows = [
        RagasQuestionScores("a", faithfulness=1.0, answer_relevancy=None),
        RagasQuestionScores("b", faithfulness=None, answer_relevancy=0.5),
    ]
    assert ragas_mod._mean([r.faithfulness for r in rows]) == pytest.approx(1.0)
    assert ragas_mod._mean([r.answer_relevancy for r in rows]) == pytest.approx(0.5)
