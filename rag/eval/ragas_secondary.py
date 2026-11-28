"""Optional RAGAS metrics (secondary to ID-based @k).

Context recall / precision need a reference answer.
Faithfulness / answer relevancy need a generated ``response``.

Requires OPENAI_API_KEY for the judge LLM (+ embeddings for answer relevancy).
Never invents scores when blocked.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass
class RagasQuestionScores:
    question_id: str
    context_recall: float | None = None
    context_precision: float | None = None
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    error: str | None = None


@dataclass
class RagasRunResult:
    enabled: bool
    blocked: str | None
    judge_model: str | None
    per_question: list[RagasQuestionScores]
    mean_context_recall: float | None = None
    mean_context_precision: float | None = None
    mean_faithfulness: float | None = None
    mean_answer_relevancy: float | None = None
    n_errors: int = 0


def _mean(values: list[float | None]) -> float | None:
    nums = [v for v in values if v is not None]
    if not nums:
        return None
    return sum(nums) / len(nums)


def _finite_or_none(raw: Any) -> float | None:
    try:
        v = float(getattr(raw, "value", raw))
    except (TypeError, ValueError):
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return v


def _append_error(row: RagasQuestionScores, msg: str) -> None:
    row.error = f"{row.error}; {msg}" if row.error else msg


def run_ragas_metrics(
    samples: list[dict[str, Any]],
    *,
    judge_model: str,
    api_key: str,
    embed_model: str | None = None,
    include_generation_metrics: bool = True,
) -> RagasRunResult:
    """Score samples with RAGAS collections metrics.

    Each sample dict needs:
      question_id, user_input, retrieved_contexts (list[str]), reference (str)
    For faithfulness / answer_relevancy also:
      response (str) — generated answer from retrieved context

    Pass the same truncated ``retrieved_contexts`` used for generation so
    Faithfulness judges what the answer model actually saw.
    """
    if not api_key.strip():
        return RagasRunResult(
            enabled=False,
            blocked="OPENAI_API_KEY missing — RAGAS judge not run (no fake scores)",
            judge_model=None,
            per_question=[],
        )
    if not samples:
        return RagasRunResult(
            enabled=True,
            blocked=None,
            judge_model=judge_model,
            per_question=[],
        )

    try:
        from openai import AsyncOpenAI, OpenAI
        from ragas.embeddings import OpenAIEmbeddings
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (
            AnswerRelevancy,
            ContextPrecisionWithReference,
            ContextRecall,
            Faithfulness,
        )
    except ImportError as exc:
        return RagasRunResult(
            enabled=False,
            blocked=f"ragas/openai import failed ({exc}); pip install -e '.[eval]'",
            judge_model=None,
            per_question=[],
        )

    # Sync client for judge LLM; async client required for AnswerRelevancy
    # embeddings (collections metric calls aembed_* inside asyncio.run).
    client = OpenAI(api_key=api_key)
    async_client = AsyncOpenAI(api_key=api_key)
    llm = llm_factory(judge_model, client=client)
    recall_metric = ContextRecall(llm=llm)
    precision_metric = ContextPrecisionWithReference(llm=llm)

    faithfulness_metric = None
    relevancy_metric = None
    if include_generation_metrics:
        faithfulness_metric = Faithfulness(llm=llm)
        emb_model = embed_model or "text-embedding-3-small"
        embeddings = OpenAIEmbeddings(client=async_client, model=emb_model)
        relevancy_metric = AnswerRelevancy(llm=llm, embeddings=embeddings)

    per_q: list[RagasQuestionScores] = []
    for sample in samples:
        qid = str(sample["question_id"])
        row = RagasQuestionScores(question_id=qid)
        user_input = sample["user_input"]
        contexts = sample["retrieved_contexts"]
        reference = sample.get("reference") or ""
        response = (sample.get("response") or "").strip()

        try:
            recall_out = recall_metric.score(
                user_input=user_input,
                retrieved_contexts=contexts,
                reference=reference,
            )
            row.context_recall = _finite_or_none(recall_out)
        except Exception as exc:  # noqa: BLE001 — record per-Q, don't abort run
            _append_error(row, f"context_recall: {exc}")

        try:
            prec_out = precision_metric.score(
                user_input=user_input,
                retrieved_contexts=contexts,
                reference=reference,
            )
            row.context_precision = _finite_or_none(prec_out)
        except Exception as exc:  # noqa: BLE001
            _append_error(row, f"context_precision: {exc}")

        if include_generation_metrics and faithfulness_metric and relevancy_metric:
            if not response:
                _append_error(row, "generation metrics skipped: empty response")
            else:
                try:
                    faith_out = faithfulness_metric.score(
                        user_input=user_input,
                        response=response,
                        retrieved_contexts=contexts,
                    )
                    row.faithfulness = _finite_or_none(faith_out)
                except Exception as exc:  # noqa: BLE001
                    _append_error(row, f"faithfulness: {exc}")

                try:
                    rel_out = relevancy_metric.score(
                        user_input=user_input,
                        response=response,
                    )
                    row.answer_relevancy = _finite_or_none(rel_out)
                except Exception as exc:  # noqa: BLE001
                    _append_error(row, f"answer_relevancy: {exc}")

        per_q.append(row)

    n_errors = sum(1 for r in per_q if r.error)
    n_scored = sum(
        1
        for r in per_q
        if r.context_recall is not None
        or r.context_precision is not None
        or r.faithfulness is not None
        or r.answer_relevancy is not None
    )
    blocked: str | None = None
    mean_recall = _mean([r.context_recall for r in per_q])
    mean_precision = _mean([r.context_precision for r in per_q])
    mean_faith = _mean([r.faithfulness for r in per_q])
    mean_relevancy = _mean([r.answer_relevancy for r in per_q])
    if per_q and n_scored == 0:
        blocked = (
            f"RAGAS secondary: all {len(per_q)} questions failed judge scoring "
            "(no fake means)"
        )
        mean_recall = None
        mean_precision = None
        mean_faith = None
        mean_relevancy = None

    return RagasRunResult(
        enabled=True,
        blocked=blocked,
        judge_model=judge_model,
        per_question=per_q,
        mean_context_recall=mean_recall,
        mean_context_precision=mean_precision,
        mean_faithfulness=mean_faith,
        mean_answer_relevancy=mean_relevancy,
        n_errors=n_errors,
    )


# Thin alias — older harness / callers used the context-only name.
run_ragas_context_metrics = run_ragas_metrics
