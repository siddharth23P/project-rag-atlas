"""ChunkConfig + Chunk models for Phase 1 indexing."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class ChunkStrategy(str, Enum):
    fixed = "fixed"
    recursive = "recursive"
    section_aware = "section_aware"
    # Merge on blank lines (paragraph pack); no embedding-time semantic split.
    paragraph = "paragraph"
    # LLM decides coherent splits (section-scoped smart/agentic chunking).
    agentic = "agentic"


class ChunkConfig(BaseModel):
    """Tunable chunking knobs. Step 5 locked default: agentic_v1_c1000_o0_std."""

    strategy: ChunkStrategy = ChunkStrategy.agentic
    chunk_size: int = Field(default=1000, ge=64, description="Splitter unit size (chars).")
    overlap: int = Field(default=0, ge=0, description="Overlap in same units as chunk_size.")
    separators: list[str] = Field(
        default_factory=lambda: ["\n\n", "\n", ". ", " "],
    )
    min_chunk_chars: int = Field(default=40, ge=1)
    strategy_version: str = "v1"

    @model_validator(mode="after")
    def _overlap_lt_size(self) -> ChunkConfig:
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be < chunk_size")
        return self

    def strategy_id(self) -> str:
        """Stable id stored on meta + every Qdrant point."""
        sep_tag = "std" if self.separators == ["\n\n", "\n", ". ", " "] else "custom"
        return (
            f"{self.strategy.value}_{self.strategy_version}"
            f"_c{self.chunk_size}_o{self.overlap}_{sep_tag}"
        )


class Chunk(BaseModel):
    """One indexed text unit with filterable metadata inheritance."""

    chunk_id: str
    doc_id: str
    ordinal: int
    text: str
    section_path: str | None = None
    token_estimate: int = 0
    # Inherited / index-time fields for Qdrant payload
    title: str = ""
    topics: list[str] = Field(default_factory=list)
    paper_type: str | None = None
    published_date: str | None = None  # RFC3339 UTC for Qdrant DATETIME payload
    chunk_strategy_id: str = ""
    embed_model: str = ""
    # Optional override; when None, derived from title+text at payload time (C1 lexical).
    special_tokens: list[str] | None = None
    schema_version: Literal["chunk_v1"] = "chunk_v1"

    def payload(self) -> dict:
        """Qdrant payload (text included for Phase 1 inspectability)."""
        if self.special_tokens is not None:
            tokens = list(self.special_tokens)
        else:
            # Lazy import avoids rag.models ↔ rag.retrieve package cycle.
            from rag.retrieve.special_tokens import extract_special_tokens

            tokens = extract_special_tokens(f"{self.title}\n{self.text}")
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "ordinal": self.ordinal,
            "text": self.text,
            "section_path": self.section_path,
            "token_estimate": self.token_estimate,
            "title": self.title,
            "topics": self.topics,
            "paper_type": self.paper_type,
            "published_date": self.published_date,
            "chunk_strategy_id": self.chunk_strategy_id,
            "embed_model": self.embed_model,
            "special_tokens": tokens,
        }
