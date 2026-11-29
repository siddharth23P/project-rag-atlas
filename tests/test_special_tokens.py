"""Special-token extractor + overlap scoring (C1 lexical gate)."""

from __future__ import annotations

from rag.retrieve.special_tokens import extract_special_tokens, score_token_overlap


def test_extracts_camel_arxiv_and_api_names() -> None:
    text = (
        "StreamingLLM uses attention sinks. See arxiv:2309.17453 and "
        "client.query_points for Qdrant. HTTPException and ECONNRESET matter."
    )
    toks = extract_special_tokens(text)
    assert "streamingllm" in toks
    assert any("2309.17453" in t for t in toks)
    assert "client.query_points" in toks or "query_points" in toks
    assert "econnreset" in toks
    assert "httpexception" in toks or "HTTPException".casefold() in toks
    # Common jargon / sentence noise must not enter the lexical bag
    assert "attention" not in toks
    assert "see" not in toks
    assert "2309" not in toks  # bare arxiv year fragment


def test_conceptual_query_may_yield_empty_or_few_specials() -> None:
    q = "why does scaled dot product attention help with gradient flow?"
    toks = extract_special_tokens(q)
    # Gate: no strong unique tokens → lexical should be skippable
    assert "attention" not in toks
    assert len(toks) <= 2


def test_overlap_score_casefold() -> None:
    q = ["StreamingLLM", "AWQ"]
    chunk = ["streamingllm", "pagedattention"]
    assert score_token_overlap(q, chunk) == 1.0
    assert score_token_overlap([], chunk) == 0.0
