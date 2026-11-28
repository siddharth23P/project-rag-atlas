"""Eval package: gold loaders (Step 3); RAGAS + @k harness (Step 4)."""

from rag.eval.integrity import IntegrityReport, validate_eval_integrity
from rag.eval.loader import load_eval_set, load_eval_set_for_doc
from rag.models.eval_case import (
    Difficulty,
    EvalCase,
    EvalSet,
    QuestionType,
    RelevantAnchor,
)

__all__ = [
    "Difficulty",
    "EvalCase",
    "EvalSet",
    "IntegrityReport",
    "QuestionType",
    "RelevantAnchor",
    "load_eval_set",
    "load_eval_set_for_doc",
    "validate_eval_integrity",
]
