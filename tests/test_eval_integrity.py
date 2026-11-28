"""Unit tests for gold integrity anti-cheat helpers."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from rag.eval.integrity import (
    IntegrityReport,
    _quote_in_chunk,
    check_case_against_chunks,
    normalize_for_match,
    parse_chunk_strategy_id,
    rebuild_chunks_for_doc,
    validate_eval_integrity,
)
from rag.eval.loader import load_eval_set_for_doc
from rag.models.chunk import Chunk
from rag.models.eval_case import Difficulty, EvalCase, QuestionType


DOC_ID = "arxiv:1706.03762"
STRATEGY = "recursive_v1_c2800_o350_std"


def _chunk(cid: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id=DOC_ID,
        ordinal=0,
        text=text,
        chunk_strategy_id=STRATEGY,
        embed_model="integrity-check",
    )


def _case(
    *,
    chunk_ids: list[str],
    quote: str = "solely on attention mechanisms",
    question_type: QuestionType = QuestionType.factual,
    question_id: str = "t_q",
) -> EvalCase:
    return EvalCase(
        question_id=question_id,
        doc_id=DOC_ID,
        question="test?",
        answer_reference="ref",
        relevant_anchors=[
            {
                "page": 1,
                "section": "Abstract",
                "quote": quote,
                "chunk_ids": chunk_ids,
            }
        ],
        question_type=question_type,
        difficulty=Difficulty.easy,
        human_approved=True,
        approved_by="test",
        approved_at=datetime(2026, 11, 28, tzinfo=timezone.utc),
    )


def test_normalize_collapses_whitespace_and_pdf_subscript_split() -> None:
    assert "dff = 2048" in normalize_for_match(
        "dimensionality\ndf f = 2048."
    )
    assert normalize_for_match("Hello\u00ad  World") == "hello world"


def test_parse_chunk_strategy_id_round_trip() -> None:
    cfg = parse_chunk_strategy_id(STRATEGY)
    assert cfg.strategy_id() == STRATEGY
    assert cfg.chunk_size == 2800
    assert cfg.overlap == 350


def test_parse_chunk_strategy_id_rejects_custom_and_non_recursive() -> None:
    with pytest.raises(ValueError, match="sep_tag=std"):
        parse_chunk_strategy_id("recursive_v1_c1000_o0_custom")
    with pytest.raises(ValueError, match="recursive only"):
        parse_chunk_strategy_id("fixed_v1_c1000_o0_std")
    with pytest.raises(ValueError, match="unparseable"):
        parse_chunk_strategy_id("not-a-strategy")


def test_quote_in_chunk_full_match_only_no_half_fallback() -> None:
    hay = (
        "On the WMT 2014 English-to-German translation task, the big transformer "
        "model (Transformer (big) in Table 2) outperforms the best previously "
        "reported models (including ensembles) by more than 2.0 BLEU, establishing "
        "a new state-of-the-art BLEU score of 28.4."
    )
    words = hay.split()
    assert _quote_in_chunk(hay, hay) is True
    assert (
        _quote_in_chunk(" ".join(words[: len(words) // 2]) + " FABRICATED TAIL", hay)
        is False
    )
    assert (
        _quote_in_chunk("FABRICATED HEAD " + " ".join(words[len(words) // 2 :]), hay)
        is False
    )


def test_check_case_rejects_invented_empty_bad_quote_single_hop() -> None:
    chunk_map = {
        f"{DOC_ID}::c0000": _chunk(
            f"{DOC_ID}::c0000", "We propose the Transformer based solely on attention mechanisms."
        ),
        f"{DOC_ID}::c0001": _chunk(
            f"{DOC_ID}::c0001", "Self-attention relates positions of a single sequence."
        ),
    }

    invented = _case(chunk_ids=[f"{DOC_ID}::c9999"], question_id="inv")
    # Bypass pydantic consistency by mutating after construct for integrity path
    object.__setattr__(invented, "relevant_chunk_ids", [f"{DOC_ID}::c9999"])
    invented.relevant_anchors[0].chunk_ids = [f"{DOC_ID}::c9999"]
    rep = IntegrityReport(doc_id=DOC_ID, strategy_id=STRATEGY, n_chunks=2)
    check_case_against_chunks(invented, chunk_map, rep)
    assert "unknown_chunk_id" in {i.code for i in rep.issues if i.level == "error"}

    bad_quote = _case(chunk_ids=[f"{DOC_ID}::c0000"], quote="NOT IN ANY CHUNK XYZ")
    rep2 = IntegrityReport(doc_id=DOC_ID, strategy_id=STRATEGY, n_chunks=2)
    check_case_against_chunks(bad_quote, chunk_map, rep2)
    assert "quote_not_in_claimed_chunks" in {
        i.code for i in rep2.issues if i.level == "error"
    }

    empty = _case(chunk_ids=[f"{DOC_ID}::c0000"])
    empty.relevant_anchors[0].chunk_ids = []
    object.__setattr__(empty, "relevant_chunk_ids", [])
    rep3 = IntegrityReport(doc_id=DOC_ID, strategy_id=STRATEGY, n_chunks=2)
    check_case_against_chunks(empty, chunk_map, rep3)
    codes = {i.code for i in rep3.issues if i.level == "error"}
    assert "empty_gold_chunk_ids" in codes
    assert "empty_relevant_chunk_ids" in codes

    # Schema already rejects single-chunk multi-hop; hit integrity path via construct.
    from rag.models.eval_case import RelevantAnchor

    mh_forced = EvalCase.model_construct(
        question_id="mh",
        doc_id=DOC_ID,
        question="multi?",
        answer_reference="ref",
        relevant_anchors=[
            RelevantAnchor.model_construct(
                page=1,
                section="Abstract",
                quote="solely on attention mechanisms",
                chunk_ids=[f"{DOC_ID}::c0000"],
            )
        ],
        question_type=QuestionType.multi_hop_within_doc,
        difficulty=Difficulty.hard,
        relevant_chunk_ids=[f"{DOC_ID}::c0000"],
        human_approved=True,
        approved_by="test",
        approved_at=datetime(2026, 11, 28, tzinfo=timezone.utc),
        notes=None,
    )
    rep4 = IntegrityReport(doc_id=DOC_ID, strategy_id=STRATEGY, n_chunks=2)
    check_case_against_chunks(mh_forced, chunk_map, rep4)
    assert "multi_hop_single_chunk" in {i.code for i in rep4.issues if i.level == "error"}


def test_validate_eval_integrity_ok_on_attention_gold() -> None:
    eval_set = load_eval_set_for_doc(DOC_ID)
    report = validate_eval_integrity(eval_set)
    assert report.ok, [i for i in report.issues if i.level == "error"]
    assert report.n_chunks == 23


def test_rebuild_chunks_count() -> None:
    chunks = rebuild_chunks_for_doc(DOC_ID, STRATEGY)
    assert len(chunks) == 23
    assert chunks[0].chunk_id.startswith(f"{DOC_ID}::c")
