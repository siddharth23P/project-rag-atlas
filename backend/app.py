"""FastAPI entry: health, retrieve, LangGraph chat.

Run: ``uvicorn backend.app:app --host 127.0.0.1 --port 8000``
"""

from __future__ import annotations

from typing import Any, Literal
from urllib.error import URLError
from urllib.request import urlopen

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.graph import run_rag
from rag.config import get_settings
from rag.observability.langfuse_tracing import traced_span
from rag.retrieve import retrieve
from rag.retrieve.qdrant_ops import collection_point_count, get_qdrant_client

# --- schemas -----------------------------------------------------------------


class HealthServiceStatus(BaseModel):
    ok: bool
    detail: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "down"]
    qdrant: HealthServiceStatus
    langfuse: HealthServiceStatus
    collection: str
    collection_points: int | None = None


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=50)
    doc_id: str | None = None
    topics: list[str] | None = None
    paper_type: str | None = None
    chunk_strategy_id: str | None = None
    mode: Literal["dense", "hybrid"] | None = None
    rerank: bool | None = None


class RetrieveHit(BaseModel):
    chunk_id: str | None = None
    doc_id: str | None = None
    score: float | None = None
    text: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class RetrieveResponse(BaseModel):
    query: str
    k: int
    mode: str
    hits: list[RetrieveHit]


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=50)
    doc_id: str | None = None
    topics: list[str] | None = None
    paper_type: str | None = None
    chunk_strategy_id: str | None = None
    mode: Literal["dense", "hybrid"] | None = None
    rerank: bool | None = None


class ChatResponse(BaseModel):
    query: str
    answer: str
    hits: list[RetrieveHit]
    mode: str
    model: str


# --- helpers -----------------------------------------------------------------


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


def _langfuse_ok(host: str, timeout: float = 2.0) -> HealthServiceStatus:
    url = f"{host.rstrip('/')}/api/public/health"
    try:
        with urlopen(url, timeout=timeout) as resp:
            code = getattr(resp, "status", 200)
            if 200 <= code < 300:
                return HealthServiceStatus(ok=True, detail=f"HTTP {code}")
            return HealthServiceStatus(ok=False, detail=f"HTTP {code}")
    except (URLError, OSError, TimeoutError) as exc:
        return HealthServiceStatus(ok=False, detail=str(exc) or exc.__class__.__name__)


def _qdrant_ok(collection: str) -> tuple[HealthServiceStatus, int | None]:
    try:
        client = get_qdrant_client()
        _ = client.get_collections()
        points = collection_point_count(collection=collection)
        return HealthServiceStatus(ok=True, detail="reachable"), points
    except Exception as exc:  # noqa: BLE001 — surface any client/network error
        return HealthServiceStatus(ok=False, detail=str(exc) or exc.__class__.__name__), None


def check_health() -> HealthResponse:
    settings = get_settings()
    collection = settings.qdrant_collection
    qdrant, points = _qdrant_ok(collection)
    langfuse = _langfuse_ok(settings.langfuse_host)

    if qdrant.ok and langfuse.ok:
        status: Literal["ok", "degraded", "down"] = "ok"
    elif qdrant.ok or langfuse.ok:
        status = "degraded"
    else:
        status = "down"

    return HealthResponse(
        status=status,
        qdrant=qdrant,
        langfuse=langfuse,
        collection=collection,
        collection_points=points,
    )


# --- app ---------------------------------------------------------------------

app = FastAPI(
    title="project-rag-atlas API",
    description="Retrieval + LangGraph RAG over research_chunks_v1",
    version="0.1.0",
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
                mode=mode,
                rerank=body.rerank,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"retrieve failed: {exc}") from exc
        span.update(output={"hit_count": len(hits)})
    return RetrieveResponse(
        query=body.query,
        k=body.k,
        mode=str(mode),
        hits=[_to_hit(h) for h in hits],
    )


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(body: ChatRequest) -> ChatResponse:
    settings = get_settings()
    if not settings.openai_api_key:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not set")
    mode = body.mode or settings.retrieve_mode
    try:
        state = run_rag(
            body.query,
            k=body.k,
            doc_id=body.doc_id,
            topics=body.topics,
            paper_type=body.paper_type,
            chunk_strategy_id=body.chunk_strategy_id,
            mode=mode,
            rerank=body.rerank,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"graph invoke failed: {exc}") from exc

    hits = [_to_hit(h) for h in (state.get("hits") or [])]
    return ChatResponse(
        query=body.query,
        answer=str(state.get("answer") or ""),
        hits=hits,
        mode=str(state.get("retrieve_mode") or mode),
        model=str(state.get("model") or settings.openai_chat_model),
    )
