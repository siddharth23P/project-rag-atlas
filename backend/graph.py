"""Minimal LangGraph RAG: retrieve → generate (gpt-4.1-mini).

Uses project settings + existing ``rag.retrieve`` / ``rag.eval.generate``.
Langfuse spans via ``traced_span`` (and optional Langfuse LangChain callback
when the installed langfuse+langchain pair supports it).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from rag.config import get_settings
from rag.eval.generate import generate_answer_from_contexts
from rag.observability.langfuse_tracing import traced_span
from rag.retrieve import retrieve


class RAGState(TypedDict, total=False):
    query: str
    k: int
    doc_id: str | None
    topics: list[str] | None
    paper_type: str | None
    chunk_strategy_id: str | None
    mode: str | None
    rerank: bool | None
    hits: list[dict[str, Any]]
    contexts: list[str]
    answer: str
    model: str
    retrieve_mode: str


def _langfuse_callbacks() -> list[Any]:
    """Best-effort Langfuse LangChain callback; empty when unavailable."""
    settings = get_settings()
    if not settings.langfuse_tracing_enabled:
        return []
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        return []
    try:
        from langfuse.callback import CallbackHandler

        return [
            CallbackHandler(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
            )
        ]
    except Exception:  # noqa: BLE001 — langchain layout / host issues
        return []


def _hit_text(hit: dict[str, Any]) -> str:
    """Prefer full payload text; fall back to preview / top-level text."""
    payload = hit.get("payload") if isinstance(hit.get("payload"), dict) else {}
    for candidate in (
        payload.get("text") if payload else None,
        hit.get("text"),
        hit.get("text_preview"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate
    return ""


def retrieve_node(state: RAGState) -> RAGState:
    query = state["query"]
    k = int(state.get("k") or 5)
    settings = get_settings()
    mode = state.get("mode")
    with traced_span(
        "graph.retrieve",
        trace_name="rag-graph",
        metadata={
            "doc_id": state.get("doc_id"),
            "k": k,
            "mode": mode or settings.retrieve_mode,
        },
        tags=["backend", "retrieve"],
        input={"query": query, "k": k},
    ) as span:
        hits = retrieve(
            query,
            k=k,
            doc_id=state.get("doc_id"),
            topics=state.get("topics"),
            paper_type=state.get("paper_type"),
            chunk_strategy_id=state.get("chunk_strategy_id"),
            mode=mode,
            rerank=state.get("rerank"),
        )
        contexts = [_hit_text(h) for h in hits if _hit_text(h)]
        used_mode = mode or settings.retrieve_mode
        span.update(
            output={
                "hit_count": len(hits),
                "chunk_ids": [h.get("chunk_id") for h in hits],
                "mode": used_mode,
            }
        )
    return {
        "hits": hits,
        "contexts": contexts,
        "retrieve_mode": str(used_mode),
    }


def generate_node(state: RAGState) -> RAGState:
    settings = get_settings()
    model = settings.openai_chat_model
    query = state["query"]
    contexts = list(state.get("contexts") or [])
    if not settings.openai_api_key:
        return {
            "answer": "",
            "model": model,
        }

    with traced_span(
        "graph.generate",
        trace_name="rag-graph-generate",
        metadata={"model": model, "n_contexts": len(contexts)},
        tags=["backend", "generate"],
        input={"query": query},
    ) as span:
        answer = generate_answer_from_contexts(
            query,
            contexts,
            api_key=settings.openai_api_key,
            model=model,
        )
        span.update(output={"answer_chars": len(answer), "model": model})
    return {"answer": answer, "model": model}


def build_graph():
    g: StateGraph = StateGraph(RAGState)
    g.add_node("retrieve", retrieve_node)
    g.add_node("generate", generate_node)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)
    return g.compile()


@lru_cache
def get_compiled_graph():
    return build_graph()


def run_rag(
    query: str,
    *,
    k: int = 5,
    doc_id: str | None = None,
    topics: list[str] | None = None,
    paper_type: str | None = None,
    chunk_strategy_id: str | None = None,
    mode: str | None = None,
    rerank: bool | None = None,
) -> RAGState:
    """Invoke retrieve → generate; returns final graph state."""
    app = get_compiled_graph()
    callbacks = _langfuse_callbacks()
    config: dict[str, Any] = {}
    if callbacks:
        config["callbacks"] = callbacks

    result = app.invoke(
        {
            "query": query,
            "k": k,
            "doc_id": doc_id,
            "topics": topics,
            "paper_type": paper_type,
            "chunk_strategy_id": chunk_strategy_id,
            "mode": mode,
            "rerank": rerank,
        },
        config=config or None,
    )
    # Flush Langfuse callback handlers when present.
    for cb in callbacks:
        flush = getattr(cb, "flush", None)
        if callable(flush):
            try:
                flush()
            except Exception:  # noqa: BLE001
                pass
    return result
