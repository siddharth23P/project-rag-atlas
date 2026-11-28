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


def test_markdown_atx_headings_from_url_docs() -> None:
    text = "\n".join(
        [
            "# 1 Models",
            "URL: https://docs.pydantic.dev/latest/concepts/models/",
            "Models inherit from BaseModel.",
            "## Basic model usage",
            "Define fields as annotated attributes.",
            "# 2 Validators",
            "Field validators run after type parsing.",
        ]
    )
    sections = split_into_sections(text)
    paths = [p for p, _ in sections]
    assert "1 Models" in paths
    assert "Basic model usage" in paths
    assert "2 Validators" in paths
    assert dict(sections)["1 Models"].startswith("URL:")
