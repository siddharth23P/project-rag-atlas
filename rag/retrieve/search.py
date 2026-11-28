"""High-level retrieve: embed query → filtered Qdrant search."""

from __future__ import annotations

from typing import Any

from rag.config import get_settings
from rag.ingest.embed import embed_query
from rag.observability.langfuse_tracing import traced_span
from rag.retrieve.qdrant_ops import search_chunks


def retrieve(
    query: str,
    *,
    k: int = 5,
    doc_id: str | None = None,
    topics: list[str] | None = None,
    paper_type: str | None = None,
    chunk_strategy_id: str | None = None,
) -> list[dict[str, Any]]:
    """Embed query and search Qdrant with optional metadata filters."""
    settings = get_settings()
    meta = {
        "run_type": "query",
        "doc_id": doc_id,
        "chunk_strategy_id": chunk_strategy_id,
        "embed_model": settings.openai_embedding_model,
        "k": k,
        "topics": topics,
        "paper_type": paper_type,
    }

    with traced_span(
        "embed.query",
        trace_name="step2-retrieve",
        metadata=meta,
        tags=["step2", "retrieve"],
        input={"query": query, "k": k},
    ) as span:
        vector = embed_query(query)
        span.update(output={"dim": len(vector)})

    with traced_span(
        "qdrant.search",
        trace_name="step2-retrieve-search",
        metadata=meta,
        tags=["step2", "search"],
        input={
            "k": k,
            "doc_id": doc_id,
            "topics": topics,
            "paper_type": paper_type,
            "chunk_strategy_id": chunk_strategy_id,
        },
    ) as span:
        hits = search_chunks(
            vector,
            k=k,
            doc_id=doc_id,
            topics=topics,
            paper_type=paper_type,
            chunk_strategy_id=chunk_strategy_id,
            embed_model=settings.openai_embedding_model,
        )
        span.update(
            output={
                "hit_count": len(hits),
                "chunk_ids": [h.get("chunk_id") for h in hits],
                "scores": [h.get("score") for h in hits],
            }
        )
    return hits
