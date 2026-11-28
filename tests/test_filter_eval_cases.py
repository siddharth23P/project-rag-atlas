"""Unit tests for approved-only vs --allow-draft filtering."""

from __future__ import annotations

from rag.eval.loader import filter_eval_cases
from rag.models.eval_case import EvalSet
from tests.conftest import DOC_ID, STRATEGY_ID, make_case, make_eval_set


def test_approved_only_default_drops_drafts() -> None:
    eval_set = make_eval_set(
        [
            make_case("q_ok", approved=True),
            make_case("q_draft", approved=False, chunk_ids=[f"{DOC_ID}::{STRATEGY_ID}::c0002"]),
        ],
        approved=False,
    )
    used = filter_eval_cases(eval_set, allow_draft=False)
    assert [c.question_id for c in used] == ["q_ok"]


def test_allow_draft_includes_all() -> None:
    eval_set = make_eval_set(
        [
            make_case("q_ok", approved=True),
            make_case("q_draft", approved=False, chunk_ids=[f"{DOC_ID}::{STRATEGY_ID}::c0002"]),
        ],
        approved=False,
    )
    used = filter_eval_cases(eval_set, allow_draft=True)
    assert [c.question_id for c in used] == ["q_ok", "q_draft"]


def test_empty_questions_list() -> None:
    empty = EvalSet.model_construct(
        schema_version="eval_v1",
        doc_id=DOC_ID,
        title="Empty",
        chunk_strategy_id=STRATEGY_ID,
        human_approved=False,
        questions=[],
    )
    assert filter_eval_cases(empty, allow_draft=False) == []
    assert filter_eval_cases(empty, allow_draft=True) == []


def test_all_drafts_means_empty_gate() -> None:
    eval_set = make_eval_set([make_case("q_draft", approved=False)], approved=False)
    assert filter_eval_cases(eval_set, allow_draft=False) == []
