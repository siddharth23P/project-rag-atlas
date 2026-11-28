"""Section heading detection for structure-aware / agentic chunking."""

from __future__ import annotations

from rag.ingest.chunk import split_into_sections


def test_finds_abstract_and_numbered_headings() -> None:
    text = "\n".join(
        [
            "Preamble fluff",
            "Abstract",
            "We propose a Transformer.",
            "1 Introduction",
            "Transformers are great.",
            "3.2 Attention",
            "Attention maps queries to values.",
        ]
    )
    sections = split_into_sections(text)
    paths = [p for p, _ in sections]
    assert "Preamble" in paths
    assert "Abstract" in paths
    assert "1 Introduction" in paths
    assert "3.2 Attention" in paths


def test_skips_table_like_numbered_lines() -> None:
    text = "\n".join(
        [
            "1 Introduction",
            "Real prose here.",
            "1 512 512",
            "More prose.",
        ]
    )
    sections = split_into_sections(text)
    paths = [p for p, _ in sections]
    assert "1 Introduction" in paths
    assert "1 512 512" not in paths
    # table-like line stays inside the introduction body
    intro = dict(sections)["1 Introduction"]
    assert "1 512 512" in intro
