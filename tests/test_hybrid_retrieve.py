"""Hybrid retrieve orchestration (mocked Qdrant / embed / rerank)."""

from __future__ import annotations

from typing import Any

import pytest

import rag.retrieve.search as search_mod


def _hit(cid: str, score: float, text: str = "t") -> dict[str, Any]:
    return {
        "id": cid,
        "chunk_id": cid,
        "score": score,
        "payload": {"text": text, "chunk_id": cid},
        "text_preview": text[:40],
    }


@pytest.fixture(autouse=True)
def _mute_langfuse(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")


def test_dense_mode_ignores_lexical(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search_mod, "embed_query", lambda q: [0.1, 0.2])
    monkeypatch.setattr(
        search_mod,
        "search_chunks",
        lambda *a, **k: [_hit("c1", 0.9), _hit("c2", 0.8)],
    )
    called = {"lex": False}

    def _lex(*a, **k):  # noqa: ANN001
        called["lex"] = True
        return [_hit("c9", 3.0)]

    monkeypatch.setattr(search_mod, "search_lexical_special_tokens", _lex)
    hits = search_mod.retrieve("StreamingLLM attention sink", k=2, mode="dense")
    assert [h["chunk_id"] for h in hits] == ["c1", "c2"]
    assert called["lex"] is False


def test_hybrid_fuses_when_specials_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search_mod, "embed_query", lambda q: [0.1])
    monkeypatch.setattr(
        search_mod,
        "search_chunks",
        lambda *a, **k: [_hit("d1", 0.9), _hit("d2", 0.5), _hit("shared", 0.4)],
    )
    monkeypatch.setattr(
        search_mod,
        "search_lexical_special_tokens",
        lambda *a, **k: [_hit("shared", 2.0), _hit("l1", 1.0)],
    )
    monkeypatch.setattr(
        search_mod,
        "rerank_hits",
        lambda query, hits, **kw: hits,  # identity
    )
    hits = search_mod.retrieve(
        "What is StreamingLLM?",
        k=3,
        mode="hybrid",
        rerank=False,
        doc_id="arxiv:2309.17453",
    )
    ids = [h["chunk_id"] for h in hits]
    assert "shared" in ids
    assert len(ids) == 3


def test_hybrid_rerank_called_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search_mod, "embed_query", lambda q: [0.1])
    monkeypatch.setattr(
        search_mod,
        "search_chunks",
        lambda *a, **k: [_hit("a", 0.9, "alpha"), _hit("b", 0.8, "beta")],
    )
    monkeypatch.setattr(
        search_mod,
        "search_lexical_special_tokens",
        lambda *a, **k: [],
    )
    seen: dict[str, Any] = {}

    def _rr(query, hits, **kw):  # noqa: ANN001
        seen["n"] = len(hits)
        # reverse order
        return list(reversed(hits))[: kw.get("top_k") or len(hits)]

    monkeypatch.setattr(search_mod, "rerank_hits", _rr)
    hits = search_mod.retrieve("AWQ quantization", k=2, mode="hybrid", rerank=True)
    assert seen.get("n") == 2
    assert [h["chunk_id"] for h in hits] == ["b", "a"]


def test_hybrid_sparse_branch_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search_mod, "embed_query", lambda q: [0.1])
    monkeypatch.setattr(
        search_mod,
        "search_chunks",
        lambda *a, **k: [_hit("d1", 0.9)],
    )
    monkeypatch.setattr(
        search_mod,
        "search_lexical_special_tokens",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("c1 should be off")),
    )
    monkeypatch.setattr(
        search_mod,
        "search_sparse_specials",
        lambda *a, **k: [_hit("s1", 1.0)],
    )
    monkeypatch.setattr(search_mod, "rerank_hits", lambda query, hits, **kw: hits)
    hits = search_mod.retrieve(
        "StreamingLLM AWQ",
        k=2,
        mode="hybrid",
        rerank=False,
        use_sparse=True,
        use_c1_lex=False,
    )
    assert {h["chunk_id"] for h in hits} == {"d1", "s1"}
