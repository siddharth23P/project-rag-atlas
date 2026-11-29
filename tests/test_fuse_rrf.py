"""RRF fusion unit tests."""

from __future__ import annotations

from rag.retrieve.fuse import reciprocal_rank_fusion


def test_rrf_prefers_shared_top_hits() -> None:
    dense = [
        {"chunk_id": "a", "score": 0.9},
        {"chunk_id": "b", "score": 0.8},
        {"chunk_id": "c", "score": 0.7},
    ]
    lex = [
        {"chunk_id": "b", "score": 2.0},
        {"chunk_id": "d", "score": 1.0},
        {"chunk_id": "a", "score": 0.5},
    ]
    fused = reciprocal_rank_fusion([dense, lex], k=60)
    ids = [h["chunk_id"] for h in fused]
    # a and b appear in both lists → should outrank single-list c/d
    assert ids[0] in {"a", "b"}
    assert set(ids) == {"a", "b", "c", "d"}
    assert all(h.get("fuse") == "rrf" for h in fused)


def test_rrf_single_list_preserves_order() -> None:
    dense = [
        {"chunk_id": "x", "score": 1.0},
        {"chunk_id": "y", "score": 0.5},
    ]
    fused = reciprocal_rank_fusion([dense], k=60)
    assert [h["chunk_id"] for h in fused] == ["x", "y"]


def test_rrf_empty() -> None:
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[]]) == []
