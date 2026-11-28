"""Optional RAGAS context recall / precision (secondary to ID-based @k).

Requires OPENAI_API_KEY for the judge LLM. Never invents scores when blocked.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class RagasQuestionScores:
    question_id: str
    context_recall: float | None = None
    context_precision: float | None = None
    error: str | None = None


@dataclass
class RagasRunResult:
    enabled: bool
    blocked: str | None
    judge_model: str | None
    per_question: list[RagasQuestionScores]
    mean_context_recall: float | None = None
    mean_context_precision: float | None = None
    n_errors: int = 0


def _mean(values: list[float | None]) -> float | None:
    nums = [v for v in values if v is not None]
    if not nums:
        return None
    return sum(nums) / len(nums)


def run_ragas_context_metrics(
    samples: list[dict[str, Any]],
    *,
    judge_model: str,
    api_key: str,
) -> RagasRunResult:
    """Score each sample with RAGAS ContextRecall + ContextPrecisionWithReference.

    Each sample dict needs:
      question_id, user_input, retrieved_contexts (list[str]), reference (str)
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
            mean_context_recall=None,
            mean_context_precision=None,
        )

    try:
        from openai import OpenAI
        from ragas.llms import llm_factory
        from ragas.metrics.collections import ContextPrecisionWithReference, ContextRecall
    except ImportError as exc:
        return RagasRunResult(
            enabled=False,
            blocked=f"ragas/openai import failed ({exc}); pip install -e '.[eval]'",
            judge_model=None,
            per_question=[],
        )

    client = OpenAI(api_key=api_key)
    llm = llm_factory(judge_model, client=client)
    recall_metric = ContextRecall(llm=llm)
    precision_metric = ContextPrecisionWithReference(llm=llm)

    per_q: list[RagasQuestionScores] = []
    for sample in samples:
        qid = str(sample["question_id"])
        row = RagasQuestionScores(question_id=qid)
        try:
            recall_out = recall_metric.score(
                user_input=sample["user_input"],
                retrieved_contexts=sample["retrieved_contexts"],
                reference=sample["reference"],
            )
            # collections metrics return MetricResult with .value
            row.context_recall = float(
                getattr(recall_out, "value", recall_out)
            )
        except Exception as exc:  # noqa: BLE001 — record per-Q, don't abort run
            row.error = f"context_recall: {exc}"

        try:
            prec_out = precision_metric.score(
                user_input=sample["user_input"],
                retrieved_contexts=sample["retrieved_contexts"],
                reference=sample["reference"],
            )
            row.context_precision = float(getattr(prec_out, "value", prec_out))
        except Exception as exc:  # noqa: BLE001
            err = f"context_precision: {exc}"
            row.error = f"{row.error}; {err}" if row.error else err

        per_q.append(row)

    n_errors = sum(1 for r in per_q if r.error)
    n_scored = sum(
        1 for r in per_q if r.context_recall is not None or r.context_precision is not None
    )
    blocked: str | None = None
    mean_recall = _mean([r.context_recall for r in per_q])
    mean_precision = _mean([r.context_precision for r in per_q])
    if per_q and n_scored == 0:
        blocked = (
            f"RAGAS secondary: all {len(per_q)} questions failed judge scoring "
            "(no fake means)"
        )
        mean_recall = None
        mean_precision = None

    return RagasRunResult(
        enabled=True,
        blocked=blocked,
        judge_model=judge_model,
        per_question=per_q,
        mean_context_recall=mean_recall,
        mean_context_precision=mean_precision,
        n_errors=n_errors,
    )
