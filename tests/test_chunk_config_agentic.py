"""Default ChunkConfig locks agentic_v1_c1000_o0_std."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from rag.models.chunk import ChunkConfig, ChunkStrategy


def test_default_strategy_id_is_agentic_lock() -> None:
    cfg = ChunkConfig()
    assert cfg.strategy == ChunkStrategy.agentic
    assert cfg.chunk_size == 1000
    assert cfg.overlap == 0
    assert cfg.strategy_id() == "agentic_v1_c1000_o0_std"


def test_agentic_knobs_in_strategy_id() -> None:
    cfg = ChunkConfig(
        strategy=ChunkStrategy.agentic,
        chunk_size=800,
        overlap=50,
        strategy_version="v2",
    )
    assert cfg.strategy_id() == "agentic_v2_c800_o50_std"


def test_overlap_must_be_lt_chunk_size() -> None:
    with pytest.raises(ValidationError, match="overlap must be < chunk_size"):
        ChunkConfig(chunk_size=1000, overlap=1000)
