"""Index-from-lock loads the agentic snapshot (formal @k)."""

from __future__ import annotations

import pytest

from rag.ingest.index_pipeline import _chunks_from_lock
from rag.models.chunk import ChunkConfig, ChunkStrategy


def test_chunks_from_lock_loads_agentic_snapshot() -> None:
    strategy_id = ChunkConfig(
        strategy=ChunkStrategy.agentic, chunk_size=1000, overlap=0
    ).strategy_id()
    chunks = _chunks_from_lock(
        "arxiv:1706.03762",
        strategy_id,
        embed_model="text-embedding-3-small",
    )
    assert len(chunks) == 63
    assert all(c.embed_model == "text-embedding-3-small" for c in chunks)
    assert all(
        c.published_date is None or c.published_date.endswith("Z") for c in chunks
    )
    assert chunks[-1].chunk_id == "arxiv:1706.03762::c0062"
    assert chunks[-1].published_date == "2017-06-12T00:00:00Z"


def test_chunks_from_lock_missing_raises() -> None:
    with pytest.raises(FileNotFoundError, match="locked chunks missing"):
        _chunks_from_lock(
            "arxiv:9999.99999",
            "agentic_v1_c1000_o0_std",
            embed_model="text-embedding-3-small",
        )
