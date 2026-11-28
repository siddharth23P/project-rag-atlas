"""Strategy-aware point ids (PR4 API: strategy hashed with chunk_id)."""

from __future__ import annotations

from rag.retrieve.qdrant_ops import point_id_for


def test_point_id_deterministic() -> None:
    a = point_id_for("arxiv:1706.03762::c0000", chunk_strategy_id="agentic_v1_c1000_o0_std")
    b = point_id_for("arxiv:1706.03762::c0000", chunk_strategy_id="agentic_v1_c1000_o0_std")
    assert a == b
    assert len(a) == 36
    assert a.count("-") == 4


def test_same_ordinal_different_strategy_differs() -> None:
    cid = "arxiv:1706.03762::c0000"
    a = point_id_for(cid, chunk_strategy_id="agentic_v1_c1000_o0_std")
    b = point_id_for(cid, chunk_strategy_id="recursive_v1_c1000_o150_std")
    assert a != b


def test_empty_strategy_falls_back_to_chunk_id_only() -> None:
    a = point_id_for("x::c0000")
    b = point_id_for("x::c0000", chunk_strategy_id="")
    assert a == b
