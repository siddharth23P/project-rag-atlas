"""Unit tests for Qdrant build_filter combinations."""

from __future__ import annotations

from qdrant_client.http import models as qm

from rag.retrieve.qdrant_ops import build_filter


def _must_keys(filt: qm.Filter) -> set[str]:
    assert filt.must is not None
    return {cond.key for cond in filt.must}  # type: ignore[union-attr]


def test_build_filter_empty() -> None:
    assert build_filter() is None


def test_build_filter_doc_id_only() -> None:
    filt = build_filter(doc_id="arxiv:1706.03762")
    assert filt is not None
    assert _must_keys(filt) == {"doc_id"}
    cond = filt.must[0]  # type: ignore[index]
    assert isinstance(cond.match, qm.MatchValue)
    assert cond.match.value == "arxiv:1706.03762"


def test_build_filter_topics_match_any() -> None:
    filt = build_filter(topics=["transformers", "attention"])
    assert filt is not None
    assert _must_keys(filt) == {"topics"}
    cond = filt.must[0]  # type: ignore[index]
    assert isinstance(cond.match, qm.MatchAny)
    assert cond.match.any == ["transformers", "attention"]


def test_build_filter_and_combination() -> None:
    filt = build_filter(
        doc_id="arxiv:1706.03762",
        topics=["transformers"],
        paper_type="foundational",
        chunk_strategy_id="recursive_v1_c1000_o150_std",
        embed_model="text-embedding-3-small",
    )
    assert filt is not None
    assert _must_keys(filt) == {
        "doc_id",
        "topics",
        "paper_type",
        "chunk_strategy_id",
        "embed_model",
    }
