"""Unit tests for Chunk.payload shape and published_date RFC3339."""

from __future__ import annotations

from datetime import date

from rag.ingest.chunk import chunk_document
from rag.models.chunk import Chunk, ChunkConfig
from rag.models.document_meta import DocumentMeta, PaperType, SourceType


PAYLOAD_KEYS = {
    "chunk_id",
    "doc_id",
    "ordinal",
    "text",
    "section_path",
    "token_estimate",
    "title",
    "topics",
    "paper_type",
    "published_date",
    "chunk_strategy_id",
    "embed_model",
}


def test_payload_keys_and_values() -> None:
    ch = Chunk(
        chunk_id="arxiv:1706.03762::recursive_v1_c2800_o350_std::c0000",
        doc_id="arxiv:1706.03762",
        ordinal=0,
        text="hello world",
        title="Attention Is All You Need",
        topics=["transformers", "attention"],
        paper_type="foundational",
        published_date="2017-06-12T00:00:00Z",
        chunk_strategy_id="recursive_v1_c2800_o350_std",
        embed_model="text-embedding-3-small",
    )
    payload = ch.payload()
    assert set(payload.keys()) == PAYLOAD_KEYS
    assert payload["chunk_id"] == ch.chunk_id
    assert payload["doc_id"] == ch.doc_id
    assert payload["ordinal"] == 0
    assert payload["text"] == "hello world"
    assert payload["topics"] == ["transformers", "attention"]
    assert payload["paper_type"] == "foundational"
    assert payload["published_date"] == "2017-06-12T00:00:00Z"
    assert payload["chunk_strategy_id"] == "recursive_v1_c2800_o350_std"
    assert payload["embed_model"] == "text-embedding-3-small"


def _sample_meta() -> DocumentMeta:
    from datetime import datetime, timezone
    from pydantic import HttpUrl

    return DocumentMeta(
        doc_id="arxiv:1706.03762",
        title="Attention Is All You Need",
        authors=["Vaswani"],
        published_date=date(2017, 6, 12),
        source=SourceType.arxiv,
        source_url=HttpUrl("https://arxiv.org/abs/1706.03762"),
        topics=["transformers", "attention"],
        paper_type=PaperType.foundational,
        pdf_sha256="a" * 64,
        ingested_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


def test_chunk_document_strategy_in_id_and_rfc3339_date() -> None:
    text = "A" * 500 + "\n\n" + "B" * 500
    cfg = ChunkConfig(chunk_size=400, overlap=40, min_chunk_chars=10)
    chunks = chunk_document(
        text,
        _sample_meta(),
        cfg,
        embed_model="text-embedding-3-small",
    )
    assert chunks
    sid = cfg.strategy_id()
    for i, ch in enumerate(chunks):
        assert ch.chunk_id == f"arxiv:1706.03762::{sid}::c{i:04d}"
        assert ch.chunk_strategy_id == sid
        assert ch.published_date == "2017-06-12T00:00:00Z"
        assert set(ch.payload().keys()) == PAYLOAD_KEYS
