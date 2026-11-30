"""Request/response models for the RAG API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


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
