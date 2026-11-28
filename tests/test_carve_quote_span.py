"""Coverage carve must keep the full gold quote after [Section:] prefix."""

from __future__ import annotations

from rag.eval.remap_gold import normalize_for_match
from scripts.remap_agentic_gold import _carve_quote_span


def test_carve_keeps_quote_when_section_prefix_would_truncate() -> None:
    # Build a long paragraph window where the quote sits near the end so a
    # naive prefix+truncate would clip the claim (Wave E BERT bert_q04 case).
    head = ("alpha beta gamma. " * 40).strip()
    quote = (
        "There are two existing strategies for apply-\n"
        "ing pre-trained language representations to down-\n"
        "stream tasks: feature-based and fine-tuning."
    )
    tail = (" more text here." * 20).strip()
    text = head + "\n\n" + quote + "\n\n" + tail
    body = _carve_quote_span(
        text,
        quote,
        section="1 Introduction",
        chunk_size=1000,
    )
    assert body is not None
    assert body.startswith("[Section: 1 Introduction]\n")
    assert len(body) <= 1000
    assert normalize_for_match(quote) in normalize_for_match(body)


def test_carve_keeps_quote_when_paragraph_exceeds_budget() -> None:
    # Huge paragraph before/after the quote — old carve truncated after prefix.
    quote = "ALPHA UNIQUE GOLD QUOTE SPAN OMEGA"
    filler = ("word " * 200).strip()
    text = filler + "\n\n" + filler + " " + quote + " " + filler + "\n\n" + filler
    body = _carve_quote_span(
        text,
        quote,
        section="4.1 Low-Rank-Parametrized Update Matrices",
        chunk_size=1000,
    )
    assert body is not None
    assert body.startswith("[Section: 4.1 Low-Rank-Parametrized Update Matrices]\n")
    assert normalize_for_match(quote) in normalize_for_match(body)
    assert len(body) <= 1000


def test_carve_overflow_when_quote_exceeds_budget() -> None:
    """Quote alone longer than budget — emit prefix + exact match (may exceed size)."""
    quote = ("LONGQUOTETOKEN " * 80).strip()  # >> 1000 once prefixed
    text = "intro\n\n" + quote + "\n\noutro"
    body = _carve_quote_span(
        text,
        quote,
        section="Abstract",
        chunk_size=1000,
    )
    assert body is not None
    assert body.startswith("[Section: Abstract]\n")
    assert normalize_for_match(quote) in normalize_for_match(body)


def test_carve_returns_none_for_missing_quote() -> None:
    body = _carve_quote_span(
        "nothing relevant here",
        "completely absent gold quote xyzzy",
        section="Abstract",
        chunk_size=1000,
    )
    assert body is None
