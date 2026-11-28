"""Unit tests for stable Qdrant point ids (strategy-aware chunk_id)."""

from __future__ import annotations

from rag.retrieve.qdrant_ops import point_id_for


def test_point_id_deterministic() -> None:
    cid = "arxiv:1706.03762::recursive_v1_c2800_o350_std::c0000"
    a = point_id_for(cid)
    b = point_id_for(cid)
    assert a == b
    # UUID string form
    assert len(a) == 36
    assert a.count("-") == 4


def test_point_id_differs_by_strategy() -> None:
    base = "arxiv:1706.03762"
    a = point_id_for(f"{base}::recursive_v1_c2800_o350_std::c0000")
    b = point_id_for(f"{base}::recursive_v1_c1000_o150_std::c0000")
    assert a != b


def test_point_id_differs_by_ordinal() -> None:
    sid = "recursive_v1_c2800_o350_std"
    a = point_id_for(f"arxiv:1706.03762::{sid}::c0000")
    b = point_id_for(f"arxiv:1706.03762::{sid}::c0001")
    assert a != b
