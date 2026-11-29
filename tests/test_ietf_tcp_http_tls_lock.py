"""IETF TCP/HTTP/TLS RFCs (url:ietf-tcp-http-tls) lock + gold fixtures (no live OpenAI)."""

from __future__ import annotations

from rag.eval.integrity import load_locked_chunks, validate_eval_integrity
from rag.eval.loader import load_eval_set_for_doc
from rag.ingest.index_pipeline import _chunks_from_lock, load_meta
from rag.models.chunk import ChunkConfig, ChunkStrategy
from rag.models.document_meta import SourceType
from rag.models.eval_case import QuestionType

DOC_ID = "url:ietf-tcp-http-tls"
STRATEGY = "agentic_v1_c1000_o0_std"
N_CHUNKS = 1672


def test_ietf_tcp_http_tls_meta_is_source_url() -> None:
    meta = load_meta(DOC_ID)
    assert meta.source == SourceType.url
    assert meta.doc_id == DOC_ID
    assert str(meta.source_url).startswith("https://www.rfc-editor.org/")
    assert meta.chunk_strategy_id == STRATEGY
    assert meta.page_count == 5
    assert len(meta.pdf_sha256) == 64
    assert "networking" in meta.topics


def test_ietf_tcp_http_tls_approved_gold_passes_integrity_via_lock() -> None:
    eval_set = load_eval_set_for_doc(DOC_ID)
    assert eval_set.human_approved is True
    assert eval_set.chunk_strategy_id == STRATEGY
    assert 8 <= len(eval_set.questions) <= 15
    assert any(
        q.question_type == QuestionType.multi_hop_within_doc for q in eval_set.questions
    )
    locked = load_locked_chunks(eval_set.doc_id, eval_set.chunk_strategy_id)
    assert locked is not None
    assert len(locked) == N_CHUNKS
    report = validate_eval_integrity(eval_set)
    assert report.ok, [i.message for i in report.issues if i.level == "error"]
    assert report.n_chunks == len(locked)


def test_ietf_tcp_http_tls_chunks_from_lock() -> None:
    strategy_id = ChunkConfig(
        strategy=ChunkStrategy.agentic, chunk_size=1000, overlap=0
    ).strategy_id()
    assert strategy_id == STRATEGY
    chunks = _chunks_from_lock(
        DOC_ID,
        strategy_id,
        embed_model="text-embedding-3-small",
    )
    assert len(chunks) == N_CHUNKS
    assert chunks[0].doc_id == DOC_ID
    assert all(c.chunk_strategy_id == STRATEGY for c in chunks)
