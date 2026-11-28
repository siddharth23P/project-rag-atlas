"""Gold remapping: full-quote only (no half-quote)."""

from __future__ import annotations

from rag.eval.remap_gold import (
    find_chunks_for_quote,
    find_chunks_for_section,
    normalize_for_match,
    remap_case,
)
from rag.models.chunk import Chunk
from rag.models.eval_case import (
    Difficulty,
    EvalCase,
    QuestionType,
    RelevantAnchor,
)


def _chunk(cid: str, text: str, section: str | None = None) -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id="doc:1",
        ordinal=0,
        text=text,
        section_path=section,
        chunk_strategy_id="agentic_v1_c1000_o0_std",
        embed_model="test",
    )


def test_normalize_for_match_unicode_whitespace() -> None:
    assert normalize_for_match("  Hello\u00ad  √dk\n") == normalize_for_match("hello √dk")


def test_exact_quote_hit() -> None:
    chunks = [_chunk("c0", "alpha beta gamma delta")]
    assert find_chunks_for_quote("beta gamma", chunks) == ["c0"]


def test_no_half_quote_fallback() -> None:
    chunks = [_chunk("c0", "alpha beta gamma delta epsilon")]
    # Full needle misses; half would have matched — must return [].
    assert find_chunks_for_quote(
        "alpha beta gamma delta THIS_TAIL_IS_FABRICATED_AND_LONG_ENOUGH",
        chunks,
    ) == []


def test_empty_quote_returns_empty() -> None:
    assert find_chunks_for_quote("", [_chunk("c0", "hello")]) == []


def test_minimal_quote_prefers_earliest_ordinal() -> None:
    """Natural+coverage duals: keep lowest ordinal when both full-match."""
    natural = Chunk(
        chunk_id="doc:1::c0001",
        doc_id="doc:1",
        ordinal=1,
        text="BERT stands for Bidirectional Encoder Representations.",
        section_path="Abstract",
        chunk_strategy_id="agentic_v1_c1000_o0_std",
        embed_model="test",
    )
    coverage = Chunk(
        chunk_id="doc:1::c0087",
        doc_id="doc:1",
        ordinal=87,
        text="Title page … BERT stands for Bidirectional Encoder Representations. more",
        section_path="Abstract",
        chunk_strategy_id="agentic_v1_c1000_o0_std",
        embed_model="test",
    )
    quote = "BERT stands for Bidirectional Encoder Representations."
    assert find_chunks_for_quote(quote, [natural, coverage]) == [
        "doc:1::c0001",
        "doc:1::c0087",
    ]
    assert find_chunks_for_quote(quote, [coverage, natural], minimal=True) == [
        "doc:1::c0001"
    ]
    case = EvalCase(
        question_id="q_min",
        doc_id="doc:1",
        question="What?",
        answer_reference="BERT",
        relevant_anchors=[
            RelevantAnchor(
                page=1,
                section="Abstract",
                quote=quote,
                chunk_ids=["old"],
            )
        ],
        question_type=QuestionType.definition,
        difficulty=Difficulty.easy,
    )
    result = remap_case(case, [coverage, natural])
    assert result.chunk_ids == ["doc:1::c0001"]


def test_section_exact_and_suffix() -> None:
    chunks = [
        _chunk("c0", "body", section="3.2 Attention"),
        _chunk("c1", "body", section="3.2.1 Scaled Dot-Product Attention"),
    ]
    assert find_chunks_for_section("3.2 Attention", chunks) == ["c0"]
    assert "c1" in find_chunks_for_section("Scaled Dot-Product Attention", chunks)


def test_remap_case_prefers_quote_over_section() -> None:
    chunks = [
        _chunk("c_section", "unrelated", section="Abstract"),
        _chunk("c_quote", "We propose the Transformer architecture here."),
    ]
    case = EvalCase(
        question_id="q1",
        doc_id="doc:1",
        question="What?",
        answer_reference="Transformer",
        relevant_anchors=[
            RelevantAnchor(
                page=1,
                section="Abstract",
                quote="We propose the Transformer architecture here.",
                chunk_ids=["old"],
            )
        ],
        question_type=QuestionType.definition,
        difficulty=Difficulty.easy,
    )
    result = remap_case(case, chunks)
    assert result.chunk_ids == ["c_quote"]
    assert result.matched_via == ["quote"]


def test_prior_id_only_if_live() -> None:
    chunks = [_chunk("doc:1::c0001", "live text")]
    case = EvalCase(
        question_id="q2",
        doc_id="doc:1",
        question="What?",
        answer_reference="x",
        relevant_anchors=[
            RelevantAnchor(
                page=1,
                section=None,
                quote=None,
                chunk_ids=["doc:1::c0001", "doc:1::c9999"],
            )
        ],
        question_type=QuestionType.factual,
        difficulty=Difficulty.easy,
    )
    result = remap_case(case, chunks)
    assert result.chunk_ids == ["doc:1::c0001"]
    assert result.matched_via == ["prior_id"]
