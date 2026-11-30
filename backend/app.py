"""FastAPI app: health, retrieve, and LangGraph chat endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException

from backend.graph import run_rag
from backend.health import check_health
from backend.schemas import (
    ChatRequest,
    ChatResponse,
    RetrieveHit,
    RetrieveRequest,
    RetrieveResponse,
)
from rag.config import get_settings
from rag.observability.langfuse_tracing import traced_span
from rag.retrieve import retrieve

app = FastAPI(
    title="project-rag-atlas API",
    description="Retrieval + minimal LangGraph RAG over research_chunks_v1",
    version="0.1.0",
)


def _to_hit(raw: dict[str, Any]) -> RetrieveHit:
    payload = raw.get("payload") if isinstance(raw.get("payload"), dict) else {}
    text = None
    if isinstance(payload, dict) and isinstance(payload.get("text"), str):
        text = payload["text"]
    elif isinstance(raw.get("text"), str):
        text = raw["text"]
    elif isinstance(raw.get("text_preview"), str):
        text = raw["text_preview"]
    return RetrieveHit(
        chunk_id=raw.get("chunk_id") or (payload.get("chunk_id") if payload else None),
        doc_id=raw.get("doc_id") or (payload.get("doc_id") if payload else None),
        score=raw.get("score"),
        text=text,
        payload=dict(payload) if payload else {},
    )


@app.get("/health")
def health():
    return check_health()


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve_endpoint(body: RetrieveRequest) -> RetrieveResponse:
    settings = get_settings()
    mode = body.mode or settings.retrieve_mode
    with traced_span(
        "api.retrieve",
        trace_name="api-retrieve",
        metadata={"k": body.k, "doc_id": body.doc_id, "mode": mode},
        tags=["api", "retrieve"],
        input={"query": body.query, "k": body.k},
    ) as span:
        try:
            hits = retrieve(
                body.query,
                k=body.k,
                doc_id=body.doc_id,
                topics=body.topics,
                paper_type=body.paper_type,
                chunk_strategy_id=body.chunk_strategy_id,
                mode=body.mode,
                rerank=body.rerank,
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=502, detail=f"retrieve failed: {exc}") from exc
        span.update(output={"hit_count": len(hits)})
    return RetrieveResponse(
        query=body.query,
        k=body.k,
        mode=str(mode),
        hits=[_to_hit(h) for h in hits],
    )


@app.post("/chat", response_model=ChatResponse)
@app.post("/graph/invoke", response_model=ChatResponse)
def chat_endpoint(body: ChatRequest) -> ChatResponse:
    settings = get_settings()
    if not settings.openai_api_key:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not set")
    try:
        state = run_rag(
            body.query,
            k=body.k,
            doc_id=body.doc_id,
            topics=body.topics,
            paper_type=body.paper_type,
            chunk_strategy_id=body.chunk_strategy_id,
            mode=body.mode,
            rerank=body.rerank,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"graph invoke failed: {exc}") from exc

    hits = [_to_hit(h) for h in (state.get("hits") or [])]
    return ChatResponse(
        query=body.query,
        answer=str(state.get("answer") or ""),
        hits=hits,
        mode=str(state.get("retrieve_mode") or body.mode or settings.retrieve_mode),
        model=str(state.get("model") or settings.openai_chat_model),
    )


def create_app() -> FastAPI:
    """Factory for uvicorn / tests."""
    return app
