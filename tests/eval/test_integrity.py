"""Unit tests for gold eval anti-cheat integrity (PR #2 nits)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from rag.eval.integrity import (
    IntegrityReport,
    _quote_in_chunk,
    check_case_against_chunks,
    normalize_for_match,
    parse_chunk_strategy_id,
    validate_eval_integrity,
)
from rag.models.chunk import Chunk, ChunkStrategy
from rag.models.eval_case import (
    Difficulty,
    EvalCase,
    EvalSet,
    QuestionType,
    RelevantAnchor,
)

DOC = "arxiv:1706.03762"
SID = "recursive_v1_c2800_o350_std"


def _chunk(cid: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id=DOC,
        ordinal=0,
        text=text,
        chunk_strategy_id=SID,
    )


def _case(
    *,
    qid: str = "t_q01",
    chunk_ids: list[str] | None = None,
    quote: str = "the transformer based solely on attention",
    question_type: QuestionType = QuestionType.factual,
    relevant_chunk_ids: list[str] | None = None,
) -> EvalCase:
    """Build a case, bypassing schema when probing integrity-only rejects."""
    ids = chunk_ids if chunk_ids is not None else [f"{DOC}::c0000"]
    flat = relevant_chunk_ids if relevant_chunk_ids is not None else ids
    return EvalCase.model_construct(
        question_id=qid,
        doc_id=DOC,
        question="probe?",
        answer_reference="probe",
        relevant_anchors=[
            RelevantAnchor.model_construct(
                page=1,
                section="Abstract",
                quote=quote,
                chunk_ids=ids,
            )
        ],
        question_type=question_type,
        difficulty=Difficulty.easy,
        relevant_chunk_ids=flat,
        human_approved=False,
        approved_by=None,
        approved_at=None,
        notes=None,
    )


def _report() -> IntegrityReport:
    return IntegrityReport(doc_id=DOC, strategy_id=SID, n_chunks=1)


# --- normalize / quote / strategy parse ---------------------------------


def test_normalize_for_match_collapses_whitespace_and_case() -> None:
    assert normalize_for_match("  Hello\n\tWORLD  ") == "hello world"


def test_normalize_for_match_strips_soft_hyphen_and_punct() -> None:
    raw = "self\u00adattention, sometimes called"
    assert "selfattention" in normalize_for_match(raw)
    assert "," not in normalize_for_match(raw)


def test_quote_in_chunk_full_match() -> None:
    hay = "We propose a new simple network architecture, the Transformer."
    assert _quote_in_chunk("the Transformer", hay) is True


def test_quote_in_chunk_rejects_partial_fabricated_tail() -> None:
    """Long quotes must match in full — half-overlap must not pass."""
    hay = (
        "We propose a new simple network architecture, the Transformer, "
        "based solely on attention mechanisms."
    )
    # Real head + fabricated tail (≥8 words total).
    bad = (
        "We propose a new simple network architecture, the Transformer, "
        "based solely on unicorn algorithms invented for this test."
    )
    assert _quote_in_chunk(bad, hay) is False
    assert _quote_in_chunk(
        "based solely on attention mechanisms",
        hay,
    ) is True


def test_quote_in_chunk_empty_quote() -> None:
    assert _quote_in_chunk("", "some chunk text here") is False
    assert _quote_in_chunk("   ", "some chunk text here") is False


def test_parse_chunk_strategy_id_round_trip() -> None:
    cfg = parse_chunk_strategy_id(SID)
    assert cfg.strategy == ChunkStrategy.recursive
    assert cfg.chunk_size == 2800
    assert cfg.overlap == 350
    assert cfg.strategy_version == "v1"
    assert cfg.strategy_id() == SID


def test_parse_chunk_strategy_id_supports_agentic_and_rejects_non_std() -> None:
    agentic = parse_chunk_strategy_id("agentic_v1_c1000_o0_std")
    assert agentic.strategy == ChunkStrategy.agentic
    assert agentic.chunk_size == 1000
    assert agentic.overlap == 0
    fixed = parse_chunk_strategy_id("fixed_v1_c1000_o0_std")
    assert fixed.strategy == ChunkStrategy.fixed
    with pytest.raises(ValueError, match="sep_tag=std"):
        parse_chunk_strategy_id("recursive_v1_c2800_o350_custom")
    with pytest.raises(ValueError, match="unparseable"):
        parse_chunk_strategy_id("not_a_strategy_id")


# --- integrity rejects --------------------------------------------------


def test_invented_chunk_id_rejected() -> None:
    real = _chunk(f"{DOC}::c0000", "the transformer based solely on attention")
    chunk_map = {real.chunk_id: real}
    case = _case(chunk_ids=[f"{DOC}::c9999"], quote="anything")
    report = _report()
    report.n_chunks = 1
    check_case_against_chunks(case, chunk_map, report)
    codes = {i.code for i in report.issues if i.level == "error"}
    assert "unknown_chunk_id" in codes


def test_empty_gold_chunk_ids_rejected() -> None:
    real = _chunk(f"{DOC}::c0000", "hello")
    case = _case(chunk_ids=[], relevant_chunk_ids=[], quote="hello")
    report = _report()
    check_case_against_chunks(case, {real.chunk_id: real}, report)
    codes = {i.code for i in report.issues if i.level == "error"}
    assert "empty_gold_chunk_ids" in codes
    assert "empty_relevant_chunk_ids" in codes


def test_bad_quote_rejected() -> None:
    real = _chunk(
        f"{DOC}::c0000",
        "We propose a new simple network architecture, the Transformer.",
    )
    case = _case(
        chunk_ids=[real.chunk_id],
        quote="this fabricated quote does not appear in the chunk at all",
    )
    report = _report()
    check_case_against_chunks(case, {real.chunk_id: real}, report)
    codes = {i.code for i in report.issues if i.level == "error"}
    assert "quote_not_in_claimed_chunks" in codes


def test_multi_hop_single_chunk_rejected() -> None:
    real = _chunk(f"{DOC}::c0000", "attention is all you need for this probe")
    case = _case(
        chunk_ids=[real.chunk_id],
        quote="attention is all you need",
        question_type=QuestionType.multi_hop_within_doc,
    )
    report = _report()
    check_case_against_chunks(case, {real.chunk_id: real}, report)
    codes = {i.code for i in report.issues if i.level == "error"}
    assert "multi_hop_single_chunk" in codes


def test_multi_hop_two_chunks_ok() -> None:
    a = _chunk(f"{DOC}::c0000", "first hop evidence about queries and keys")
    b = _chunk(f"{DOC}::c0001", "second hop evidence about bleu score 28.4")
    case = EvalCase.model_construct(
        question_id="t_mh",
        doc_id=DOC,
        question="multi?",
        answer_reference="both",
        relevant_anchors=[
            RelevantAnchor.model_construct(
                page=1, section="A", quote="queries and keys", chunk_ids=[a.chunk_id]
            ),
            RelevantAnchor.model_construct(
                page=2, section="B", quote="bleu score 28.4", chunk_ids=[b.chunk_id]
            ),
        ],
        question_type=QuestionType.multi_hop_within_doc,
        difficulty=Difficulty.hard,
        relevant_chunk_ids=[a.chunk_id, b.chunk_id],
        human_approved=False,
        approved_by=None,
        approved_at=None,
        notes=None,
    )
    report = IntegrityReport(doc_id=DOC, strategy_id=SID, n_chunks=2)
    check_case_against_chunks(case, {a.chunk_id: a, b.chunk_id: b}, report)
    assert report.ok


def test_validate_eval_integrity_with_injected_chunks() -> None:
    """End-to-end report path with prebuilt chunks (no PDF)."""
    real = _chunk(f"{DOC}::c0000", "the transformer based solely on attention")
    good = _case(chunk_ids=[real.chunk_id], quote="transformer based solely")
    bad = _case(
        qid="t_bad",
        chunk_ids=[f"{DOC}::c9999"],
        quote="transformer based solely",
    )
    eval_set = EvalSet.model_construct(
        schema_version="eval_v1",
        doc_id=DOC,
        title="Attention Is All You Need",
        chunk_strategy_id=SID,
        human_approved=False,
        notes=None,
        questions=[good, bad],
    )
    report = validate_eval_integrity(eval_set, chunks=[real])
    assert report.n_chunks == 1
    assert not report.ok
    assert any(i.code == "unknown_chunk_id" and i.question_id == "t_bad" for i in report.issues)


def test_schema_also_rejects_empty_and_single_chunk_multi_hop() -> None:
    """Pydantic gate mirrors integrity for empty / single-chunk multi-hop."""
    with pytest.raises(ValueError, match="empty relevant_chunk_ids"):
        EvalCase(
            question_id="x",
            doc_id=DOC,
            question="?",
            answer_reference="a",
            relevant_anchors=[RelevantAnchor(page=1, quote="q", chunk_ids=[])],
            question_type=QuestionType.factual,
        )
    with pytest.raises(ValueError, match="multi_hop_within_doc needs"):
        EvalCase(
            question_id="x",
            doc_id=DOC,
            question="?",
            answer_reference="a",
            relevant_anchors=[
                RelevantAnchor(page=1, quote="q", chunk_ids=[f"{DOC}::c0000"])
            ],
            question_type=QuestionType.multi_hop_within_doc,
        )


def test_schema_rejects_relevant_chunk_id_mismatch() -> None:
    with pytest.raises(ValueError, match="relevant_chunk_ids must equal"):
        EvalCase(
            question_id="x",
            doc_id=DOC,
            question="?",
            answer_reference="a",
            relevant_anchors=[
                RelevantAnchor(page=1, quote="q", chunk_ids=[f"{DOC}::c0000"])
            ],
            question_type=QuestionType.factual,
            relevant_chunk_ids=[f"{DOC}::c0000", f"{DOC}::c0001"],
        )


def test_schema_rejects_approved_missing_page_or_quote() -> None:
    approved_at = datetime(2026, 11, 28, tzinfo=UTC)
    with pytest.raises(ValueError, match="approved anchors require page \\+ quote"):
        EvalCase(
            question_id="x",
            doc_id=DOC,
            question="?",
            answer_reference="a",
            relevant_anchors=[
                RelevantAnchor(quote="has quote no page", chunk_ids=[f"{DOC}::c0000"])
            ],
            question_type=QuestionType.factual,
            human_approved=True,
            approved_by="tester",
            approved_at=approved_at,
        )
    with pytest.raises(ValueError, match="approved anchors require page \\+ quote"):
        EvalCase(
            question_id="x",
            doc_id=DOC,
            question="?",
            answer_reference="a",
            relevant_anchors=[
                RelevantAnchor(page=1, quote="  ", chunk_ids=[f"{DOC}::c0000"])
            ],
            question_type=QuestionType.factual,
            human_approved=True,
            approved_by="tester",
            approved_at=approved_at,
        )


def test_integrity_rejects_chunk_id_inconsistency() -> None:
    real = _chunk(f"{DOC}::c0000", "the transformer based solely on attention")
    case = _case(
        chunk_ids=[real.chunk_id],
        relevant_chunk_ids=[real.chunk_id, f"{DOC}::c0001"],
        quote="transformer based solely",
    )
    report = _report()
    check_case_against_chunks(case, {real.chunk_id: real}, report)
    codes = {i.code for i in report.issues if i.level == "error"}
    assert "chunk_id_inconsistency" in codes


def test_integrity_rejects_approved_missing_page_and_quote() -> None:
    real = _chunk(f"{DOC}::c0000", "attention mechanisms only")
    case = EvalCase.model_construct(
        question_id="t_appr",
        doc_id=DOC,
        question="probe?",
        answer_reference="probe",
        relevant_anchors=[
            RelevantAnchor.model_construct(
                page=None,
                section="Abstract",
                quote="",
                chunk_ids=[real.chunk_id],
            )
        ],
        question_type=QuestionType.factual,
        difficulty=Difficulty.easy,
        relevant_chunk_ids=[real.chunk_id],
        human_approved=True,
        approved_by="tester",
        approved_at=None,
        notes=None,
    )
    report = _report()
    check_case_against_chunks(case, {real.chunk_id: real}, report)
    codes = {i.code for i in report.issues if i.level == "error"}
    assert "approved_missing_page" in codes
    assert "approved_missing_quote" in codes
