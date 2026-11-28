"""DocumentMeta.v1 — frozen Phase 1 metadata schema."""

from __future__ import annotations

from datetime import date, datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl, field_validator


class PaperType(str, Enum):
    foundational = "foundational"
    survey = "survey"
    method = "method"
    systems = "systems"
    eval = "eval"


class RelationType(str, Enum):
    prerequisite = "prerequisite"
    extends = "extends"
    contrasts = "contrasts"


class SourceType(str, Enum):
    arxiv = "arxiv"
    doi = "doi"
    url = "url"
    semantic_scholar = "semantic_scholar"
    manual = "manual"


class RelatedPaper(BaseModel):
    title: str
    doc_id: str | None = None
    relation: RelationType


class DocumentMeta(BaseModel):
    """Locked DocumentMeta.v1 schema (Phase 1)."""

    schema_version: Literal["v1"] = "v1"
    doc_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    published_date: date | None = None
    source: SourceType
    source_url: HttpUrl
    abstract: str | None = None
    topics: list[str] = Field(default_factory=list)
    paper_type: PaperType | None = None
    related_papers: list[RelatedPaper] = Field(default_factory=list)
    language: str = "en"
    page_count: int | None = None
    pdf_sha256: str
    ingested_at: datetime
    chunk_strategy_id: str = ""
    # Pipeline hygiene: when True, re-runs must not overwrite human edits.
    human_locked: bool = False
    # Present when LLM assist was skipped or fields need review.
    needs_human_edit: list[str] = Field(default_factory=list)

    @field_validator("pdf_sha256")
    @classmethod
    def _sha256_hex(cls, v: str) -> str:
        v = v.lower().strip()
        if len(v) != 64 or any(c not in "0123456789abcdef" for c in v):
            raise ValueError("pdf_sha256 must be 64-char lowercase hex")
        return v

    @field_validator("ingested_at")
    @classmethod
    def _utc(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            return v.replace(tzinfo=timezone.utc)
        return v.astimezone(timezone.utc)

    def to_json_dict(self) -> dict:
        return self.model_dump(mode="json")
