"""Unit tests for EvalCase / EvalSet schema anti-cheat validators."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from rag.models.eval_case import (
    Difficulty,
    EvalCase,
    EvalSet,
    QuestionType,
    RelevantAnchor,
)


def _approved_kwargs() -> dict:
    return {
        "human_approved": True,
        "approved_by": "test",
        "approved_at": datetime(2026, 11, 28, tzinfo=timezone.utc),
    }


def _base_case(**overrides: object) -> dict:
    data: dict = {
        "question_id": "attn_q_test",
        "doc_id": "arxiv:1706.03762",
        "question": "What is the Transformer?",
        "answer_reference": "Attention-only architecture.",
        "relevant_anchors": [
            {
                "page": 1,
                "section": "Abstract",
                "quote": "based solely on attention mechanisms",
                "chunk_ids": ["arxiv:1706.03762::c0000"],
            }
        ],
        "question_type": QuestionType.definition,
        "difficulty": Difficulty.easy,
    }
    data.update(overrides)
    return data


def test_fill_relevant_chunk_ids_from_anchors() -> None:
    case = EvalCase.model_validate(_base_case())
    assert case.relevant_chunk_ids == ["arxiv:1706.03762::c0000"]


def test_empty_chunk_ids_rejected() -> None:
    with pytest.raises(ValidationError, match="empty relevant_chunk_ids"):
        EvalCase.model_validate(
            _base_case(
                relevant_anchors=[
                    {"page": 1, "quote": "hello", "chunk_ids": []},
                ]
            )
        )


def test_relevant_chunk_ids_must_match_anchor_union() -> None:
    with pytest.raises(ValidationError, match="relevant_chunk_ids must equal"):
        EvalCase.model_validate(
            _base_case(
                relevant_chunk_ids=["arxiv:1706.03762::c9999"],
            )
        )


def test_multi_hop_requires_two_chunks() -> None:
    with pytest.raises(ValidationError, match="multi_hop_within_doc needs"):
        EvalCase.model_validate(
            _base_case(
                question_type=QuestionType.multi_hop_within_doc,
                relevant_anchors=[
                    {
                        "page": 1,
                        "quote": "a",
                        "chunk_ids": ["arxiv:1706.03762::c0000"],
                    },
                    {
                        "page": 2,
                        "quote": "b",
                        "chunk_ids": ["arxiv:1706.03762::c0000"],
                    },
                ],
            )
        )


def test_approved_requires_page_and_quote() -> None:
    with pytest.raises(ValidationError, match="approved anchors require page"):
        EvalCase.model_validate(
            _base_case(
                relevant_anchors=[
                    {
                        "section": "Abstract",
                        "quote": "",
                        "chunk_ids": ["arxiv:1706.03762::c0000"],
                    }
                ],
                **_approved_kwargs(),
            )
        )


def test_eval_set_file_approval_requires_all_questions() -> None:
    draft = EvalCase.model_validate(_base_case())
    with pytest.raises(ValidationError, match="every question approved"):
        EvalSet(
            doc_id="arxiv:1706.03762",
            title="Attention Is All You Need",
            chunk_strategy_id="recursive_v1_c2800_o350_std",
            human_approved=True,
            questions=[draft],
        )


def test_relevant_anchor_needs_some_location() -> None:
    with pytest.raises(ValidationError, match="RelevantAnchor needs"):
        RelevantAnchor()
