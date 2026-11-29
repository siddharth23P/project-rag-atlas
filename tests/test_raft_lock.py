"""Raft consensus (url:raft-consensus) lock + gold fixtures (no live OpenAI)."""

from __future__ import annotations

from rag.eval.integrity import load_locked_chunks, validate_eval_integrity
from rag.eval.loader import load_eval_set_for_doc
from rag.ingest.index_pipeline import _chunks_from_lock, load_meta
from rag.ingest.oa_pdf_seeds import RAFT_CONSENSUS, doc_id_for_oa_pdf_slug
from rag.models.chunk import ChunkConfig, ChunkStrategy
from rag.models.document_meta import SourceType
from rag.models.eval_case import QuestionType

DOC_ID = "url:raft-consensus"
STRATEGY = "agentic_v1_c1000_o0_std"


def test_raft_seed_and_meta() -> None:
    assert doc_id_for_oa_pdf_slug("raft-consensus") == DOC_ID
    assert RAFT_CONSENSUS.slug == "raft-consensus"
    meta = load_meta(DOC_ID)
    assert meta.source == SourceType.url
    assert meta.doc_id == DOC_ID
    assert "raft.github.io" in str(meta.source_url)
    assert meta.chunk_strategy_id == STRATEGY
    assert meta.page_count == 18
    assert len(meta.pdf_sha256) == 64
    assert "distributed" in meta.topics


def test_raft_approved_gold_passes_integrity_via_lock() -> None:
    eval_set = load_eval_set_for_doc(DOC_ID)
    assert eval_set.human_approved is True
    assert eval_set.chunk_strategy_id == STRATEGY
    assert 8 <= len(eval_set.questions) <= 15
    assert any(q.question_type == QuestionType.multi_hop_within_doc for q in eval_set.questions)
    locked = load_locked_chunks(eval_set.doc_id, eval_set.chunk_strategy_id)
    assert locked is not None
    assert len(locked) == 116
    report = validate_eval_integrity(eval_set)
    assert report.ok, [i.message for i in report.issues if i.level == "error"]


def test_raft_chunks_from_lock() -> None:
    strategy_id = ChunkConfig(strategy=ChunkStrategy.agentic, chunk_size=1000, overlap=0).strategy_id()
    chunks = _chunks_from_lock(DOC_ID, strategy_id, embed_model="text-embedding-3-small")
    assert len(chunks) == 116
    assert all(c.chunk_strategy_id == STRATEGY for c in chunks)
