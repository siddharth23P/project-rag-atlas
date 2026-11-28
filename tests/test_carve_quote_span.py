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
