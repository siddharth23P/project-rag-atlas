"""High-level retrieve: dense and optional hybrid (special-token lexical + RRF + CE)."""

from __future__ import annotations

from typing import Any, Literal

from rag.config import get_settings
from rag.ingest.embed import embed_query
from rag.observability.langfuse_tracing import traced_span
from rag.retrieve.fuse import reciprocal_rank_fusion
from rag.retrieve.qdrant_ops import search_chunks, search_lexical_special_tokens
from rag.retrieve.rerank import rerank_hits
from rag.retrieve.special_tokens import extract_special_tokens

RetrieveMode = Literal["dense", "hybrid"]


def _normalize_mode(mode: str | None) -> RetrieveMode:
    raw = (mode or "dense").strip().lower()
    if raw in {"hybrid", "hybride", "h"}:
        return "hybrid"
    return "dense"


def retrieve(
    query: str,
    *,
    k: int = 5,
    doc_id: str | None = None,
    topics: list[str] | None = None,
    paper_type: str | None = None,
    chunk_strategy_id: str | None = None,
    mode: str | None = None,
    rerank: bool | None = None,
    k_dense: int | None = None,
    k_lex: int | None = None,
) -> list[dict[str, Any]]:
    """Embed query and search Qdrant with optional metadata filters.

    ``mode=dense`` (default until gates clear): pure cosine (today's path).
    ``mode=hybrid``: metadata filter → dense + gated special-token lexical → RRF
    → optional local cross-encoder rerank → top ``k``.
    """
    settings = get_settings()
    use_mode = _normalize_mode(mode if mode is not None else settings.retrieve_mode)
    do_rerank = settings.retrieve_rerank if rerank is None else bool(rerank)
    dense_n = int(k_dense if k_dense is not None else settings.retrieve_k_dense)
    lex_n = int(k_lex if k_lex is not None else settings.retrieve_k_lex)
    # Always oversample at least k for the dense branch.
    dense_n = max(dense_n, k)

    meta = {
        "run_type": "query",
        "doc_id": doc_id,
        "chunk_strategy_id": chunk_strategy_id,
        "embed_model": settings.openai_embedding_model,
        "k": k,
        "topics": topics,
        "paper_type": paper_type,
        "retrieve_mode": use_mode,
        "retrieve_rerank": do_rerank and use_mode == "hybrid",
    }

    with traced_span(
        "embed.query",
        trace_name="step2-retrieve",
        metadata=meta,
        tags=["step2", "retrieve"],
        input={"query": query, "k": k, "mode": use_mode},
    ) as span:
        vector = embed_query(query)
        span.update(output={"dim": len(vector)})

    filter_kwargs = {
        "doc_id": doc_id,
        "topics": topics,
        "paper_type": paper_type,
        "chunk_strategy_id": chunk_strategy_id,
        "embed_model": settings.openai_embedding_model,
    }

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
            "mode": use_mode,
        },
    ) as span:
        dense_hits = search_chunks(vector, k=dense_n, **filter_kwargs)

        if use_mode == "dense":
            hits = dense_hits[:k]
            span.update(
                output={
                    "hit_count": len(hits),
                    "chunk_ids": [h.get("chunk_id") for h in hits],
                    "scores": [h.get("score") for h in hits],
                    "mode": "dense",
                    "lexical_fired": False,
                }
            )
            return hits

        specials = extract_special_tokens(query)
        lexical_hits: list[dict[str, Any]] = []
        lexical_fired = bool(specials)
        if lexical_fired:
            with traced_span(
                "retrieve.lexical",
                metadata={**meta, "special_tokens": specials},
                tags=["step2", "lexical"],
                input={"n_specials": len(specials), "k_lex": lex_n},
            ) as lex_span:
                lexical_hits = search_lexical_special_tokens(
                    specials,
                    k=lex_n,
                    **filter_kwargs,
                )
                lex_span.update(
                    output={
                        "hit_count": len(lexical_hits),
                        "chunk_ids": [h.get("chunk_id") for h in lexical_hits],
                    }
                )

        with traced_span(
            "retrieve.fuse",
            metadata=meta,
            tags=["step2", "fuse"],
            input={
                "n_dense": len(dense_hits),
                "n_lex": len(lexical_hits),
                "rrf_k": settings.retrieve_rrf_k,
            },
        ) as fuse_span:
            lists = [dense_hits]
            if lexical_hits:
                lists.append(lexical_hits)
            fused = reciprocal_rank_fusion(lists, k=settings.retrieve_rrf_k)
            fuse_span.update(output={"fused_count": len(fused)})

        hits = fused
        if do_rerank and hits:
            with traced_span(
                "retrieve.rerank",
                metadata={**meta, "rerank_model": settings.retrieve_rerank_model},
                tags=["step2", "rerank"],
                input={"n": len(hits), "top_k": k},
            ) as rr_span:
                hits = rerank_hits(
                    query,
                    hits,
                    model_name=settings.retrieve_rerank_model,
                    top_k=k,
                )
                rr_span.update(
                    output={
                        "hit_count": len(hits),
                        "chunk_ids": [h.get("chunk_id") for h in hits],
                    }
                )
        else:
            hits = hits[:k]

        span.update(
            output={
                "hit_count": len(hits),
                "chunk_ids": [h.get("chunk_id") for h in hits],
                "scores": [h.get("score") for h in hits],
                "mode": "hybrid",
                "lexical_fired": lexical_fired,
                "n_specials": len(specials),
                "rerank": bool(do_rerank),
            }
        )
    return hits
