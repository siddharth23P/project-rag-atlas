"""Unit tests for backend graph wiring (no live Qdrant/OpenAI)."""

from __future__ import annotations

from typing import Any

import pytest

from backend.app import ChatRequest, RetrieveRequest
from backend.graph import RAGState, build_graph, generate_node, retrieve_node


def test_schema_defaults() -> None:
    r = RetrieveRequest(query="what is attention?")
    assert r.k == 5
    assert r.mode is None
    c = ChatRequest(query="hello")
    assert c.k == 5


def test_build_graph_compiles() -> None:
    app = build_graph()
    assert app is not None


def test_retrieve_node_calls_retrieve(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_retrieve(query: str, **kwargs: Any) -> list[dict[str, Any]]:
        calls.append({"query": query, **kwargs})
        return [
            {
                "chunk_id": "c1",
                "doc_id": "arxiv:1706.03762",
                "score": 0.9,
                "text": "multi-head attention",
            }
        ]

    monkeypatch.setattr("backend.graph.retrieve", fake_retrieve)
    out = retrieve_node(
        RAGState(query="attention", k=3, doc_id="arxiv:1706.03762", mode="dense")
    )
    assert calls and calls[0]["query"] == "attention"
    assert calls[0]["k"] == 3
    assert len(out["hits"]) == 1
    assert out["contexts"] == ["multi-head attention"]
    assert out["retrieve_mode"] == "dense"


def test_generate_node_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    class _S:
        openai_api_key = None
        openai_chat_model = "gpt-4.1-mini"

    monkeypatch.setattr("backend.graph.get_settings", lambda: _S())
    out = generate_node(RAGState(query="q", contexts=["ctx"], hits=[]))
    assert out["answer"] == ""
    assert out["model"] == "gpt-4.1-mini"


def test_generate_node_calls_openai_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    class _S:
        openai_api_key = "sk-test"
        openai_chat_model = "gpt-4.1-mini"

    monkeypatch.setattr("backend.graph.get_settings", lambda: _S())
    monkeypatch.setattr(
        "backend.graph.generate_answer_from_contexts",
        lambda q, ctx, **kw: "grounded answer",
    )
    out = generate_node(RAGState(query="q", contexts=["excerpt"]))
    assert out["answer"] == "grounded answer"


def test_retrieve_endpoint_resolves_default_dense_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Omitted request mode must pass settings.retrieve_mode into retrieve()."""
    from backend import app as app_mod

    calls: list[dict[str, Any]] = []

    class _S:
        retrieve_mode = "dense"

    def fake_retrieve(query: str, **kwargs: Any) -> list[dict[str, Any]]:
        calls.append({"query": query, **kwargs})
        return [{"chunk_id": "c1", "doc_id": "d1", "score": 0.9, "text": "t"}]

    monkeypatch.setattr(app_mod, "get_settings", lambda: _S())
    monkeypatch.setattr(app_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(
        app_mod,
        "traced_span",
        lambda *a, **k: __import__("contextlib").nullcontext(
            type("S", (), {"update": lambda self, **kw: None})()
        ),
    )

    body = RetrieveRequest(query="attention")
    assert body.mode is None
    resp = app_mod.retrieve_endpoint(body)
    assert calls and calls[0].get("mode") == "dense"
    assert resp.mode == "dense"


def test_chat_endpoint_resolves_default_dense_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Omitted chat mode must pass settings.retrieve_mode into run_rag()."""
    from backend import app as app_mod

    calls: list[dict[str, Any]] = []

    class _S:
        retrieve_mode = "dense"
        openai_api_key = "sk-test"
        openai_chat_model = "gpt-4.1-mini"

    def fake_run_rag(query: str, **kwargs: Any) -> dict[str, Any]:
        calls.append({"query": query, **kwargs})
        return {
            "answer": "ok",
            "hits": [],
            "retrieve_mode": kwargs.get("mode") or "dense",
            "model": "gpt-4.1-mini",
        }

    monkeypatch.setattr(app_mod, "get_settings", lambda: _S())
    monkeypatch.setattr(app_mod, "run_rag", fake_run_rag)

    body = ChatRequest(query="hello")
    assert body.mode is None
    resp = app_mod.chat_endpoint(body)
    assert calls and calls[0].get("mode") == "dense"
    assert resp.mode == "dense"
