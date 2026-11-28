"""Agentic chunker falls back without network when LLM fails."""

from __future__ import annotations

from typing import Any

from rag.ingest import agentic_chunk as ac
from rag.models.chunk import ChunkConfig, ChunkStrategy


class _BoomClient:
    def __init__(self) -> None:
        self.chat = self

    @property
    def completions(self) -> Any:
        return self

    def create(self, **kwargs: Any) -> Any:
        raise RuntimeError("boom")


class _EmptyClient:
    def __init__(self) -> None:
        self.chat = self

    @property
    def completions(self) -> Any:
        return self

    def create(self, **kwargs: Any) -> Any:
        class _Msg:
            content = '{"chunks":[]}'

        class _Choice:
            message = _Msg()

        class _Resp:
            choices = [_Choice()]

        return _Resp()


def test_openai_raise_uses_recursive_fallback() -> None:
    ac.reset_fallback_stats()
    cfg = ChunkConfig(strategy=ChunkStrategy.agentic, chunk_size=100, overlap=0)
    window = "A" * 250
    pieces = ac._llm_split_window(
        section_path="Abstract",
        window=window,
        config=cfg,
        client=_BoomClient(),
        model="gpt-test",
    )
    assert pieces
    assert all(p[0] == "Abstract" for p in pieces)
    assert all(len(p[1]) <= cfg.chunk_size for p in pieces)
    assert ac.get_fallback_stats()["llm_fallback"] == 1


def test_empty_llm_json_uses_fallback() -> None:
    ac.reset_fallback_stats()
    cfg = ChunkConfig(strategy=ChunkStrategy.agentic, chunk_size=80, overlap=0)
    pieces = ac._llm_split_window(
        section_path="Intro",
        window="word " * 40,
        config=cfg,
        client=_EmptyClient(),
        model="gpt-test",
    )
    assert pieces
    assert ac.get_fallback_stats()["llm_fallback"] == 1


def test_oversized_llm_piece_recursively_split() -> None:
    class _HugeClient:
        def __init__(self) -> None:
            self.chat = self

        @property
        def completions(self) -> Any:
            return self

        def create(self, **kwargs: Any) -> Any:
            huge = "Z" * 500

            class _Msg:
                content = '{"chunks":[{"title":"t","text":"' + huge + '"}]}'

            class _Choice:
                message = _Msg()

            class _Resp:
                choices = [_Choice()]

            return _Resp()

    ac.reset_fallback_stats()
    cfg = ChunkConfig(strategy=ChunkStrategy.agentic, chunk_size=100, overlap=0)
    pieces = ac._llm_split_window(
        section_path="S",
        window="ignored",
        config=cfg,
        client=_HugeClient(),
        model="gpt-test",
    )
    assert pieces
    assert all(len(p[1]) <= cfg.chunk_size for p in pieces)
    assert ac.get_fallback_stats()["llm_ok"] == 1
