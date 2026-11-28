"""Shared fixtures for eval / harness unit tests (no live OpenAI or Qdrant)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from rag.models.eval_case import (
    Difficulty,
    EvalCase,
    EvalSet,
    QuestionType,
    RelevantAnchor,
)

DOC_ID = "arxiv:test.0001"
STRATEGY_ID = "recursive_v1_c2800_o350_std"


@pytest.fixture
def doc_id() -> str:
    return DOC_ID


@pytest.fixture
def strategy_id() -> str:
    return STRATEGY_ID


def make_case(
    question_id: str,
    *,
    doc_id: str = DOC_ID,
    approved: bool = False,
    chunk_ids: list[str] | None = None,
    relevant_chunk_ids: list[str] | None = None,
) -> EvalCase:
    ids = chunk_ids if chunk_ids is not None else [f"{doc_id}::{STRATEGY_ID}::c0001"]
    kwargs: dict = {
        "question_id": question_id,
        "doc_id": doc_id,
        "question": f"Question {question_id}?",
        "answer_reference": "Gold answer.",
        "relevant_anchors": [
            RelevantAnchor(page=1, section="1 Intro", quote="verbatim span", chunk_ids=ids)
        ],
        "question_type": QuestionType.factual,
        "difficulty": Difficulty.easy,
        "human_approved": approved,
    }
    if relevant_chunk_ids is not None:
        kwargs["relevant_chunk_ids"] = relevant_chunk_ids
    if approved:
        kwargs["approved_by"] = "tester"
        kwargs["approved_at"] = datetime(2026, 11, 28, 10, 0, tzinfo=timezone.utc)
    return EvalCase(**kwargs)


def make_eval_set(
    questions: list[EvalCase],
    *,
    doc_id: str = DOC_ID,
    approved: bool | None = None,
) -> EvalSet:
    if approved is None:
        approved = bool(questions) and all(q.human_approved for q in questions)
    return EvalSet(
        doc_id=doc_id,
        title="Test Paper",
        chunk_strategy_id=STRATEGY_ID,
        human_approved=approved,
        questions=questions,
    )
