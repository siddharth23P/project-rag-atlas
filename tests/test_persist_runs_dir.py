"""Artifact persist path uses runs_dir_for."""

from __future__ import annotations

from pathlib import Path

import pytest

import rag.eval.harness as harness
from rag.eval.harness import EvalRunResult
from tests.conftest import DOC_ID, STRATEGY_ID


def test_persist_run_uses_runs_dir_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(harness, "ensure_data_dirs", lambda: None)
    monkeypatch.setattr(
        harness,
        "runs_dir_for",
        lambda doc_id=None: tmp_path / "runs" / (doc_id or "x").replace(":", "_"),
    )
    result = EvalRunResult(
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
        blocked="test block",
        run_id="20261128T000000Z_arxiv_test_0001_strat",
        created_at="2026-11-28T00:00:00+00:00",
    )
    path = harness._persist_run(result)
    assert path.parent == tmp_path / "runs" / "arxiv_test.0001"
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert '"blocked": "test block"' in text
    assert DOC_ID in text
