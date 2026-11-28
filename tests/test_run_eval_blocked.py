"""Blocked-path stubs for run_eval / CLI — no invented scores, no live deps."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

import rag.eval.harness as harness
from rag.eval.harness import EvalRunResult, format_metric_table
from rag.ingest.embed import MissingOpenAIKeyError
from tests.conftest import DOC_ID, STRATEGY_ID, make_case, make_eval_set


@pytest.fixture(autouse=True)
def _mute_langfuse(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")


def _patch_eval_set(monkeypatch: pytest.MonkeyPatch, eval_set) -> None:
    monkeypatch.setattr(harness, "load_eval_set_for_doc", lambda doc_id: eval_set)


def test_missing_openai_key_blocks_without_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    eval_set = make_eval_set([make_case("q1", approved=True)])
    _patch_eval_set(monkeypatch, eval_set)

    def _raise() -> str:
        raise MissingOpenAIKeyError("OPENAI_API_KEY is missing (test)")

    monkeypatch.setattr(harness, "require_openai_api_key", _raise)

    result = harness.run_eval(DOC_ID, persist=False, skip_ragas=True)
    assert result.blocked is not None
    assert "OPENAI_API_KEY" in result.blocked
    assert result.aggregate_atk == {}
    assert result.per_question == []


def test_no_approved_questions_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    eval_set = make_eval_set([make_case("q_draft", approved=False)], approved=False)
    _patch_eval_set(monkeypatch, eval_set)

    result = harness.run_eval(DOC_ID, allow_draft=False, persist=False, skip_ragas=True)
    assert result.blocked is not None
    assert "No approved questions" in result.blocked
    assert result.n_questions_used == 0
    assert result.aggregate_atk == {}


def test_empty_gold_ids_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    eval_set = make_eval_set([make_case("q1", approved=True)])
    _patch_eval_set(monkeypatch, eval_set)
    monkeypatch.setattr(harness, "require_openai_api_key", lambda: "sk-test")
    monkeypatch.setattr(harness, "get_qdrant_client", lambda: MagicMock())
    monkeypatch.setattr(harness, "collection_point_count", lambda *a, **k: 10)
    monkeypatch.setattr(harness, "_relevant_ids_for_case", lambda case: [])

    result = harness.run_eval(DOC_ID, persist=False, skip_ragas=True)
    assert result.blocked is not None
    assert "Empty gold chunk ids" in result.blocked
    assert result.aggregate_atk == {}


def test_empty_doc_scoped_collection_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    eval_set = make_eval_set([make_case("q1", approved=True)])
    _patch_eval_set(monkeypatch, eval_set)
    monkeypatch.setattr(harness, "require_openai_api_key", lambda: "sk-test")
    monkeypatch.setattr(harness, "get_qdrant_client", lambda: MagicMock())

    seen: dict = {}

    def _count(client=None, collection=None, **kwargs):  # noqa: ANN001
        seen.update(kwargs)
        return 0

    monkeypatch.setattr(harness, "collection_point_count", _count)

    result = harness.run_eval(DOC_ID, persist=False, skip_ragas=True)
    assert result.blocked is not None
    assert "No indexed points" in result.blocked
    assert seen.get("doc_id") == DOC_ID
    assert seen.get("chunk_strategy_id") == STRATEGY_ID
    assert result.collection_points == 0
    assert result.aggregate_atk == {}


def test_format_metric_table_draft_and_dashes() -> None:
    result = EvalRunResult(
        doc_id=DOC_ID,
        chunk_strategy_id=STRATEGY_ID,
        embed_model="text-embedding-3-small",
        judge_model="gpt-4.1-mini",
        ks=[3, 5],
        allow_draft=True,
        n_questions_total=1,
        n_questions_used=1,
        skipped_unapproved=0,
        collection_points=0,
        aggregate_atk={
            "k3": {"recall_at_k": None, "precision_at_k": None, "mrr": None},
            "k5": {"recall_at_k": 0.5, "precision_at_k": 0.25, "mrr": 1.0},
        },
    )
    table = format_metric_table(result)
    assert "[DRAFT]" in table
    assert "MRR@k" in table
    assert "—" in table


def test_cli_main_returns_2_when_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import run_eval as cli

    blocked = EvalRunResult(
        doc_id=DOC_ID,
        chunk_strategy_id=STRATEGY_ID,
        embed_model="m",
        judge_model="j",
        ks=[5],
        allow_draft=False,
        n_questions_total=0,
        n_questions_used=0,
        skipped_unapproved=0,
        collection_points=0,
        blocked="OPENAI_API_KEY is missing (test)",
    )
    monkeypatch.setattr(cli, "run_eval", lambda *a, **k: blocked)
    assert cli.main(["--doc-id", DOC_ID, "--no-persist", "--skip-ragas"]) == 2


def test_cli_main_returns_0_when_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import run_eval as cli

    ok = EvalRunResult(
        doc_id=DOC_ID,
        chunk_strategy_id=STRATEGY_ID,
        embed_model="m",
        judge_model="j",
        ks=[5],
        allow_draft=False,
        n_questions_total=1,
        n_questions_used=1,
        skipped_unapproved=0,
        collection_points=3,
        aggregate_atk={"k5": {"recall_at_k": 1.0, "precision_at_k": 0.5, "mrr": 1.0}},
        blocked=None,
    )
    monkeypatch.setattr(cli, "run_eval", lambda *a, **k: ok)
    assert cli.main(["--doc-id", DOC_ID, "--no-persist", "--skip-ragas"]) == 0
