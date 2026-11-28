"""Unit tests for gold id selection (flattened vs anchor fallback)."""

from __future__ import annotations

from rag.eval.harness import _relevant_ids_for_case
from rag.models.eval_case import (
    Difficulty,
    EvalCase,
    QuestionType,
    RelevantAnchor,
)
from tests.conftest import DOC_ID, STRATEGY_ID, make_case


def test_prefers_relevant_chunk_ids() -> None:
    case = make_case("q1", chunk_ids=[f"{DOC_ID}::{STRATEGY_ID}::c0001"])
    assert case.relevant_chunk_ids  # filled by validator from anchors
    assert _relevant_ids_for_case(case) == list(case.relevant_chunk_ids)


def test_falls_back_to_anchor_chunk_ids() -> None:
    # Bypass validator fill so relevant_chunk_ids stays empty at runtime.
    case = EvalCase.model_construct(
        question_id="q_fb",
        doc_id=DOC_ID,
        question="Fallback?",
        answer_reference="A",
        relevant_anchors=[
            RelevantAnchor(
                page=2,
                quote="span",
                chunk_ids=[
                    f"{DOC_ID}::{STRATEGY_ID}::c0010",
                    f"{DOC_ID}::{STRATEGY_ID}::c0011",
                ],
            )
        ],
        relevant_chunk_ids=[],
        question_type=QuestionType.factual,
        difficulty=Difficulty.easy,
        human_approved=False,
        approved_by=None,
        approved_at=None,
        notes=None,
    )
    assert _relevant_ids_for_case(case) == [
        f"{DOC_ID}::{STRATEGY_ID}::c0010",
        f"{DOC_ID}::{STRATEGY_ID}::c0011",
    ]


def test_empty_gold_ids() -> None:
    case = EvalCase.model_construct(
        question_id="q_empty",
        doc_id=DOC_ID,
        question="Empty?",
        answer_reference="A",
        relevant_anchors=[RelevantAnchor(page=1, quote="x", chunk_ids=[])],
        relevant_chunk_ids=[],
        question_type=QuestionType.factual,
        difficulty=Difficulty.easy,
        human_approved=False,
        approved_by=None,
        approved_at=None,
        notes=None,
    )
    assert _relevant_ids_for_case(case) == []
