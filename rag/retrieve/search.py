"""High-level retrieve: dense and optional hybrid (special-token lexical + RRF + CE)."""

from __future__ import annotations

from typing import Any, Literal

from rag.config import get_settings
from rag.ingest.embed import embed_query
from rag.observability.langfuse_tracing import traced_span
from rag.retrieve.fuse import reciprocal_rank_fusion
from rag.retrieve.qdrant_ops import (
    search_chunks,
    search_lexical_special_tokens,
    search_sparse_specials,
)
from rag.retrieve.rerank import rerank_hits
from rag.retrieve.sparse_specials import sparse_from_query
from rag.retrieve.special_tokens import extract_special_tokens

RetrieveMode = Literal["dense", "hybrid"]


def _normalize_mode(mode: str | None) -> RetrieveMode:
    raw = (mode or "dense").strip().lower()
    if raw in {"hybrid", "hybride", "h"}:
        return "hybrid"
    return "dense"


def _branch_hits_for_query(
    query: str,
    *,
    dense_n: int,
    lex_n: int,
    filter_kwargs: dict[str, Any],
    use_c1_lex: bool,
    use_sparse: bool,
    rrf_k: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Dense (+ optional C1 lex / C2 sparse) → RRF for one query string."""
    vector = embed_query(query)
    dense_hits = search_chunks(vector, k=dense_n, **filter_kwargs)
    lists: list[list[dict[str, Any]]] = [dense_hits]
    specials = extract_special_tokens(query)
    lexical_hits: list[dict[str, Any]] = []
    sparse_hits: list[dict[str, Any]] = []
    lexical_fired = False
    sparse_fired = False

    if use_c1_lex and specials:
        lexical_fired = True
        lexical_hits = search_lexical_special_tokens(
            specials,
            k=lex_n,
            **filter_kwargs,
        )
        if lexical_hits:
            lists.append(lexical_hits)

    if use_sparse and specials:
        sparse_vec = sparse_from_query(query)
        if sparse_vec is not None:
            sparse_fired = True
            sparse_hits = search_sparse_specials(
                sparse_vec,
                k=lex_n,
                **filter_kwargs,
            )
            if sparse_hits:
                lists.append(sparse_hits)

    fused = reciprocal_rank_fusion(lists, k=rrf_k)
    meta = {
        "n_dense": len(dense_hits),
        "n_lex": len(lexical_hits),
        "n_sparse": len(sparse_hits),
        "lexical_fired": lexical_fired,
        "sparse_fired": sparse_fired,
        "n_specials": len(specials),
        "fused_count": len(fused),
    }
    return fused, meta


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
    use_sparse: bool | None = None,
    use_c1_lex: bool | None = None,
    query_rewrite: bool | None = None,
    query_rewrite_n: int | None = None,
    ce_chunk_context: bool | None = None,
) -> list[dict[str, Any]]:
    """Embed query and search Qdrant with optional metadata filters.

    ``mode=dense`` (default until gates clear): pure cosine (today's path).
    ``mode=hybrid``: metadata filter → dense + gated special-token lexical
    (C1 and/or C2 sparse) → RRF → optional local cross-encoder rerank → top ``k``.
    Optional multi-query rewrite (E3) fuses per-rewrite candidate lists first.
    """
    settings = get_settings()
    use_mode = _normalize_mode(mode if mode is not None else settings.retrieve_mode)
    do_rerank = settings.retrieve_rerank if rerank is None else bool(rerank)
    dense_n = int(k_dense if k_dense is not None else settings.retrieve_k_dense)
    lex_n = int(k_lex if k_lex is not None else settings.retrieve_k_lex)
    # Always oversample at least k for the dense branch.
    dense_n = max(dense_n, k)
    do_sparse = settings.retrieve_sparse if use_sparse is None else bool(use_sparse)
    do_c1 = settings.retrieve_c1_lex if use_c1_lex is None else bool(use_c1_lex)
    do_rewrite = (
        settings.retrieve_query_rewrite if query_rewrite is None else bool(query_rewrite)
    )
    n_rewrites = int(
        query_rewrite_n
        if query_rewrite_n is not None
        else settings.retrieve_query_rewrite_n
    )
    use_ctx = (
        settings.retrieve_ce_chunk_context
        if ce_chunk_context is None
        else bool(ce_chunk_context)
    )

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
        "retrieve_sparse": do_sparse and use_mode == "hybrid",
        "retrieve_c1_lex": do_c1 and use_mode == "hybrid",
        "retrieve_query_rewrite": do_rewrite and use_mode == "hybrid",
        "retrieve_ce_chunk_context": use_ctx and do_rerank and use_mode == "hybrid",
    }

    filter_kwargs = {
        "doc_id": doc_id,
        "topics": topics,
        "paper_type": paper_type,
        "chunk_strategy_id": chunk_strategy_id,
        "embed_model": settings.openai_embedding_model,
    }

    if use_mode == "dense":
        with traced_span(
            "embed.query",
            trace_name="step2-retrieve",
            metadata=meta,
            tags=["step2", "retrieve"],
            input={"query": query, "k": k, "mode": use_mode},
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
                "mode": use_mode,
            },
        ) as span:
            dense_hits = search_chunks(vector, k=dense_n, **filter_kwargs)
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

    # --- hybrid ---
    queries = [query]
    if do_rewrite and n_rewrites > 0:
        with traced_span(
            "retrieve.query_rewrite",
            metadata=meta,
            tags=["step2", "rewrite"],
            input={"n": n_rewrites},
        ) as rw_span:
            from rag.retrieve.query_rewrite import rewrite_queries

            rewrites = rewrite_queries(query, n=n_rewrites)
            queries = [query, *rewrites]
            rw_span.update(output={"n_queries": len(queries), "rewrites": rewrites})

    branch_lists: list[list[dict[str, Any]]] = []
    branch_meta: list[dict[str, Any]] = []
    with traced_span(
        "qdrant.search",
        trace_name="step2-retrieve-search",
        metadata=meta,
        tags=["step2", "search"],
        input={
            "k": k,
            "doc_id": doc_id,
            "mode": use_mode,
            "n_queries": len(queries),
            "k_dense": dense_n,
            "k_lex": lex_n,
        },
    ) as span:
        for q in queries:
            fused_q, q_meta = _branch_hits_for_query(
                q,
                dense_n=dense_n,
                lex_n=lex_n,
                filter_kwargs=filter_kwargs,
                use_c1_lex=do_c1,
                use_sparse=do_sparse,
                rrf_k=settings.retrieve_rrf_k,
            )
            branch_lists.append(fused_q)
            branch_meta.append(q_meta)

        if len(branch_lists) == 1:
            fused = branch_lists[0]
        else:
            with traced_span(
                "retrieve.fuse_multiquery",
                metadata=meta,
                tags=["step2", "fuse"],
                input={"n_lists": len(branch_lists)},
            ) as mq_span:
                fused = reciprocal_rank_fusion(
                    branch_lists, k=settings.retrieve_rrf_k
                )
                mq_span.update(output={"fused_count": len(fused)})

        hits = fused
        if do_rerank and hits:
            with traced_span(
                "retrieve.rerank",
                metadata={**meta, "rerank_model": settings.retrieve_rerank_model},
                tags=["step2", "rerank"],
                input={"n": len(hits), "top_k": k, "ce_chunk_context": use_ctx},
            ) as rr_span:
                hits = rerank_hits(
                    query,
                    hits,
                    model_name=settings.retrieve_rerank_model,
                    top_k=k,
                    use_chunk_context=use_ctx,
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
                "branch_meta": branch_meta,
                "n_queries": len(queries),
                "rerank": bool(do_rerank),
                "sparse": bool(do_sparse),
                "c1_lex": bool(do_c1),
            }
        )
    return hits
