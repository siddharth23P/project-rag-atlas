"""Dynamo SOSP07 (url:dynamo-sosp07) lock + gold fixtures (no live OpenAI)."""
from __future__ import annotations
from rag.eval.integrity import load_locked_chunks, validate_eval_integrity
from rag.eval.loader import load_eval_set_for_doc
from rag.ingest.index_pipeline import _chunks_from_lock, load_meta
from rag.ingest.oa_pdf_seeds import DYNAMO_SOSP07, doc_id_for_oa_pdf_slug
from rag.models.chunk import ChunkConfig, ChunkStrategy
from rag.models.document_meta import SourceType
from rag.models.eval_case import QuestionType
DOC_ID="url:dynamo-sosp07"; STRATEGY="agentic_v1_c1000_o0_std"
def test_dynamo_seed_and_meta() -> None:
    assert doc_id_for_oa_pdf_slug("dynamo-sosp07")==DOC_ID
    assert DYNAMO_SOSP07.slug=="dynamo-sosp07"
    meta=load_meta(DOC_ID)
    assert meta.source==SourceType.url and meta.doc_id==DOC_ID
    assert "allthingsdistributed.com" in str(meta.source_url)
    assert meta.chunk_strategy_id==STRATEGY and meta.page_count==16
    assert "distributed" in meta.topics
def test_dynamo_gold_integrity() -> None:
    ev=load_eval_set_for_doc(DOC_ID)
    assert ev.human_approved and 8<=len(ev.questions)<=15
    assert any(q.question_type==QuestionType.multi_hop_within_doc for q in ev.questions)
    locked=load_locked_chunks(DOC_ID, STRATEGY); assert locked and len(locked)==125
    report=validate_eval_integrity(ev); assert report.ok
def test_dynamo_chunks_from_lock() -> None:
    sid=ChunkConfig(strategy=ChunkStrategy.agentic, chunk_size=1000, overlap=0).strategy_id()
    chunks=_chunks_from_lock(DOC_ID, sid, embed_model="text-embedding-3-small")
    assert len(chunks)==125
