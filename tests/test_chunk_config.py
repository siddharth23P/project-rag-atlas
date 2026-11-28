"""Unit tests for ChunkConfig validation and strategy_id."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from rag.models.chunk import ChunkConfig, ChunkStrategy


def test_default_strategy_id() -> None:
    cfg = ChunkConfig()
    assert cfg.strategy == ChunkStrategy.recursive
    assert cfg.strategy_id() == "recursive_v1_c2800_o350_std"


def test_strategy_id_reflects_knobs() -> None:
    cfg = ChunkConfig(chunk_size=1000, overlap=150, strategy_version="v2")
    assert cfg.strategy_id() == "recursive_v2_c1000_o150_std"


def test_strategy_id_custom_separators() -> None:
    cfg = ChunkConfig(separators=["\n\n", "\n"])
    assert cfg.strategy_id().endswith("_custom")
    assert "recursive_v1_c2800_o350_custom" == cfg.strategy_id()


def test_overlap_must_be_lt_chunk_size() -> None:
    with pytest.raises(ValidationError, match="overlap must be < chunk_size"):
        ChunkConfig(chunk_size=100, overlap=100)

    with pytest.raises(ValidationError, match="overlap must be < chunk_size"):
        ChunkConfig(chunk_size=100, overlap=200)


def test_overlap_zero_ok() -> None:
    cfg = ChunkConfig(chunk_size=1000, overlap=0)
    assert cfg.strategy_id() == "recursive_v1_c1000_o0_std"
