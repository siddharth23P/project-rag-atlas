"""Eval package: gold loaders (Step 3); @k + RAGAS (Step 4); remap for ablation (Step 5)."""

from rag.eval.harness import EvalRunResult, format_metric_table, run_eval
from rag.eval.integrity import IntegrityReport, validate_eval_integrity
from rag.eval.loader import filter_eval_cases, load_eval_set, load_eval_set_for_doc
from rag.eval.metrics_atk import AtKScores, precision_at_k, recall_at_k, reciprocal_rank, score_atk
from rag.models.eval_case import (
    Difficulty,
    EvalCase,
    EvalSet,
    QuestionType,
    RelevantAnchor,
)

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
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "run_eval",
    "score_atk",
    "validate_eval_integrity",
]
