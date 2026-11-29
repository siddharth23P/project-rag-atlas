"""Eval package: gold loaders (Step 3); RAGAS + @k harness (Step 4); remap (Step 5).

Heavy harness / Qdrant imports are lazy so ``from rag.eval import load_eval_set``
does not pull retrieve/OpenAI deps.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rag.eval.integrity import IntegrityReport, validate_eval_integrity
from rag.eval.loader import filter_eval_cases, load_eval_set, load_eval_set_for_doc
from rag.eval.metrics_atk import (
    AtKScores,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    score_atk,
)
from rag.models.eval_case import (
    Difficulty,
    EvalCase,
    EvalSet,
    QuestionType,
    RelevantAnchor,
)

if TYPE_CHECKING:
    from rag.eval.harness import EvalRunResult

__all__ = [
    "AtKScores",
    "Difficulty",
    "EvalCase",
    "EvalRunResult",
    "EvalSet",
    "IntegrityReport",
    "QuestionType",
    "RelevantAnchor",
    "filter_eval_cases",
    "format_metric_table",
    "load_eval_set",
    "load_eval_set_for_doc",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "run_eval",
    "score_atk",
    "validate_eval_integrity",
]


def __getattr__(name: str) -> Any:
    if name in {"EvalRunResult", "format_metric_table", "run_eval"}:
        from rag.eval import harness as _harness

        return getattr(_harness, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
