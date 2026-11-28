"""Integrity against locked agentic snapshot (no live OpenAI)."""

from __future__ import annotations

from rag.eval.integrity import (
    _quote_in_chunk,
    load_locked_chunks,
    parse_chunk_strategy_id,
    validate_eval_integrity,
)
from rag.eval.loader import load_eval_set_for_doc
from rag.models.chunk import ChunkStrategy


def test_parse_agentic_strategy_id() -> None:
    cfg = parse_chunk_strategy_id("agentic_v1_c1000_o0_std")
    assert cfg.strategy == ChunkStrategy.agentic
    assert cfg.strategy_id() == "agentic_v1_c1000_o0_std"


def test_quote_requires_full_match() -> None:
    assert _quote_in_chunk("alpha beta gamma", "zzz alpha beta gamma zzz")
    assert not _quote_in_chunk(
        "alpha beta gamma FABRICATED_TAIL_THAT_MUST_FAIL",
        "zzz alpha beta gamma zzz",
    )


def test_approved_agentic_gold_passes_integrity_via_lock() -> None:
    eval_set = load_eval_set_for_doc("arxiv:1706.03762")
    assert eval_set.human_approved is True
    assert eval_set.chunk_strategy_id == "agentic_v1_c1000_o0_std"
    locked = load_locked_chunks(eval_set.doc_id, eval_set.chunk_strategy_id)
    assert locked is not None
    assert len(locked) > 0
    report = validate_eval_integrity(eval_set)
    assert report.ok, [i.message for i in report.issues if i.level == "error"]
    assert report.n_chunks == len(locked)


def test_bert_approved_agentic_gold_passes_integrity_via_lock() -> None:
    eval_set = load_eval_set_for_doc("arxiv:1810.04805")
    assert eval_set.human_approved is True
    assert eval_set.chunk_strategy_id == "agentic_v1_c1000_o0_std"
    assert 8 <= len(eval_set.questions) <= 14
    locked = load_locked_chunks(eval_set.doc_id, eval_set.chunk_strategy_id)
    assert locked is not None
    assert len(locked) > 0
    report = validate_eval_integrity(eval_set)
    assert report.ok, [i.message for i in report.issues if i.level == "error"]
    assert report.n_chunks == len(locked)
