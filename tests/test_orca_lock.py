"""Orca OSDI22 OA PDF (url:orca-osdi22) lock + gold fixtures (no live OpenAI)."""

from __future__ import annotations

from rag.config.allowlist import host_allowed
from rag.eval.integrity import load_locked_chunks, validate_eval_integrity
from rag.eval.loader import load_eval_set_for_doc
from rag.ingest.index_pipeline import _chunks_from_lock, load_meta
from rag.ingest.oa_pdf_seeds import ORCA_OSDI22, doc_id_for_oa_pdf_slug
from rag.models.chunk import ChunkConfig, ChunkStrategy
from rag.models.document_meta import SourceType
from rag.models.eval_case import QuestionType

DOC_ID = "url:orca-osdi22"
STRATEGY = "agentic_v1_c1000_o0_std"


def test_orca_doc_id_and_usenix_allowlisted() -> None:
    assert doc_id_for_oa_pdf_slug("orca-osdi22") == DOC_ID
    assert host_allowed(ORCA_OSDI22.pdf_url)
    assert host_allowed("https://usenix.org/system/files/osdi22-yu.pdf")


def test_orca_meta_is_source_url_pdf() -> None:
    meta = load_meta(DOC_ID)
    assert meta.source == SourceType.url
    assert "usenix.org" in str(meta.source_url)
    assert meta.chunk_strategy_id == STRATEGY
    assert meta.page_count == 19
    assert meta.paper_type is not None
    assert meta.paper_type.value == "systems"


def test_orca_approved_gold_passes_integrity_via_lock() -> None:
    eval_set = load_eval_set_for_doc(DOC_ID)
    assert eval_set.human_approved is True
    assert eval_set.chunk_strategy_id == STRATEGY
    assert 8 <= len(eval_set.questions) <= 15
    assert any(
        q.question_type == QuestionType.multi_hop_within_doc for q in eval_set.questions
    )
    locked = load_locked_chunks(eval_set.doc_id, eval_set.chunk_strategy_id)
    assert locked is not None
    assert len(locked) == 127
    report = validate_eval_integrity(eval_set)
    assert report.ok, [i.message for i in report.issues if i.level == "error"]
    assert report.n_chunks == len(locked)


def test_orca_chunks_from_lock() -> None:
    strategy_id = ChunkConfig(
        strategy=ChunkStrategy.agentic, chunk_size=1000, overlap=0
    ).strategy_id()
    assert strategy_id == STRATEGY
    chunks = _chunks_from_lock(
        DOC_ID,
        strategy_id,
        embed_model="text-embedding-3-small",
    )
    assert len(chunks) == 127
    assert chunks[0].doc_id == DOC_ID
    assert all(c.chunk_strategy_id == STRATEGY for c in chunks)
