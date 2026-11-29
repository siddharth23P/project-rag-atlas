"""Unit tests for Chunk.payload key-set (RFC3339 covered in test_rfc3339_date)."""

from __future__ import annotations

from rag.models.chunk import Chunk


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
    "special_tokens",
}


def test_payload_keys_and_values() -> None:
    ch = Chunk(
        chunk_id="arxiv:1706.03762::c0000",
        doc_id="arxiv:1706.03762",
        ordinal=0,
        text="hello world",
        title="Attention Is All You Need",
        topics=["transformers", "attention"],
        paper_type="foundational",
        published_date="2017-06-12T00:00:00Z",
        chunk_strategy_id="recursive_v1_c1000_o150_std",
        embed_model="text-embedding-3-small",
    )
    payload = ch.payload()
    assert set(payload.keys()) == PAYLOAD_KEYS
    assert payload["chunk_id"] == ch.chunk_id
    assert payload["doc_id"] == ch.doc_id
    assert payload["ordinal"] == 0
    assert payload["text"] == "hello world"
    assert payload["section_path"] is None
    assert payload["topics"] == ["transformers", "attention"]
    assert payload["paper_type"] == "foundational"
    assert payload["published_date"] == "2017-06-12T00:00:00Z"
    assert payload["chunk_strategy_id"] == "recursive_v1_c1000_o150_std"
    assert payload["embed_model"] == "text-embedding-3-small"
    assert isinstance(payload["special_tokens"], list)


def test_payload_published_date_rfc3339_shape() -> None:
    """Payload carries RFC3339 Zulu; helper coverage lives in test_rfc3339_date."""
    ch = Chunk(
        chunk_id="arxiv:1706.03762::c0001",
        doc_id="arxiv:1706.03762",
        ordinal=1,
        text="x",
        published_date="2017-06-12T00:00:00Z",
        chunk_strategy_id="agentic_v1_c1000_o0_std",
    )
    assert ch.payload()["published_date"] == "2017-06-12T00:00:00Z"
    assert ch.payload()["published_date"].endswith("T00:00:00Z")
