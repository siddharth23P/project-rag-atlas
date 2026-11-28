"""Blocked-path stubs for run_eval / CLI — no invented scores, no live deps."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import rag.eval.harness as harness
from rag.eval.harness import EvalRunResult
from rag.ingest.embed import MissingOpenAIKeyError
from tests.conftest import DOC_ID, STRATEGY_ID, make_case, make_eval_set


@pytest.fixture(autouse=True)
def _mute_langfuse(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")


def _patch_eval_set(monkeypatch: pytest.MonkeyPatch, eval_set) -> None:
    monkeypatch.setattr(harness, "load_eval_set_for_doc", lambda doc_id: eval_set)


def test_no_approved_questions_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    eval_set = make_eval_set([make_case("q_draft", approved=False)], approved=False)
    _patch_eval_set(monkeypatch, eval_set)

    result = harness.run_eval(DOC_ID, allow_draft=False, persist=False, skip_ragas=True)
    assert result.blocked is not None
    assert "No approved questions" in result.blocked
    assert result.n_questions_used == 0
    assert result.aggregate_atk == {}


def test_cli_exit_2_when_no_approved(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import run_eval as cli

    blocked = EvalRunResult(
        doc_id=DOC_ID,
        chunk_strategy_id=STRATEGY_ID,
        embed_model="m",
        judge_model="j",
        ks=[5],
        allow_draft=False,
        n_questions_total=1,
        n_questions_used=0,
        skipped_unapproved=1,
        collection_points=0,
        blocked=(
            "No approved questions — set human_approved=true or pass --allow-draft "
            "for a dry run on drafts"
        ),
    )
    monkeypatch.setattr(cli, "run_eval", lambda *a, **k: blocked)
    assert cli.main(["--doc-id", DOC_ID, "--no-persist", "--skip-ragas"]) == 2


def test_skip_ragas_sets_blocked_and_skips_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    eval_set = make_eval_set([make_case("q1", approved=True)])
    _patch_eval_set(monkeypatch, eval_set)
    monkeypatch.setattr(harness, "require_openai_api_key", lambda: "sk-test")
    monkeypatch.setattr(harness, "get_qdrant_client", lambda: MagicMock())
    monkeypatch.setattr(harness, "collection_point_count", lambda *a, **k: 3)

    def _retrieve(question, **kwargs):  # noqa: ANN001, ANN003
        return [
            {
                "chunk_id": f"{DOC_ID}::{STRATEGY_ID}::c0001",
                "score": 0.9,
                "payload": {"text": "context span"},
            }
        ]

    monkeypatch.setattr(harness, "retrieve", _retrieve)

    gen_calls: list[object] = []

    def _gen(*a, **k):  # noqa: ANN002, ANN003
        gen_calls.append((a, k))
        return "should not run"

    monkeypatch.setattr(harness, "generate_answer_from_contexts", _gen)

    result = harness.run_eval(DOC_ID, persist=False, skip_ragas=True)
    assert result.blocked is None
    assert result.ragas.get("blocked") == "--skip-ragas"
    assert gen_calls == []
    assert all(r.generated_answer is None for r in result.per_question)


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


def test_persist_artifact_includes_gen_metric_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    eval_set = make_eval_set([make_case("q1", approved=True)])
    _patch_eval_set(monkeypatch, eval_set)
    monkeypatch.setattr(harness, "require_openai_api_key", lambda: "sk-test")
    monkeypatch.setattr(harness, "get_qdrant_client", lambda: MagicMock())
    monkeypatch.setattr(harness, "collection_point_count", lambda *a, **k: 3)
    monkeypatch.setattr(
        harness,
        "retrieve",
        lambda *a, **k: [
            {
                "chunk_id": f"{DOC_ID}::{STRATEGY_ID}::c0001",
                "score": 0.9,
                "payload": {"text": "ctx"},
            }
        ],
    )
    monkeypatch.setattr(harness, "RUNS_DIR", tmp_path)

    result = harness.run_eval(DOC_ID, persist=True, skip_ragas=True)
    assert result.artifact_path is not None
    assert result.artifact_path.exists()
    payload = json.loads(result.artifact_path.read_text(encoding="utf-8"))
    assert "mean_faithfulness" in payload["ragas"]
    assert "mean_answer_relevancy" in payload["ragas"]
    assert payload["per_question"][0]["generated_answer"] is None
    assert payload["ragas"]["blocked"] == "--skip-ragas"
