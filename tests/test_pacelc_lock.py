"""PACELC Abadi (url:pacelc-abadi) lock + gold fixtures."""
from __future__ import annotations
from rag.eval.integrity import load_locked_chunks, validate_eval_integrity
from rag.eval.loader import load_eval_set_for_doc
from rag.ingest.index_pipeline import _chunks_from_lock, load_meta
from rag.ingest.oa_pdf_seeds import PACELC_ABADI, doc_id_for_oa_pdf_slug
from rag.models.chunk import ChunkConfig, ChunkStrategy
from rag.models.document_meta import SourceType
from rag.models.eval_case import QuestionType
DOC_ID="url:pacelc-abadi"; STRATEGY="agentic_v1_c1000_o0_std"
def test_pacelc_meta() -> None:
    assert doc_id_for_oa_pdf_slug("pacelc-abadi")==DOC_ID
    meta=load_meta(DOC_ID)
    assert meta.source==SourceType.url and meta.chunk_strategy_id==STRATEGY and meta.page_count==6
    assert "distributed" in meta.topics and "databases" in meta.topics
def test_pacelc_gold() -> None:
    ev=load_eval_set_for_doc(DOC_ID)
    assert ev.human_approved and any(q.question_type==QuestionType.multi_hop_within_doc for q in ev.questions)
    locked=load_locked_chunks(DOC_ID, STRATEGY); assert len(locked)==38
    assert validate_eval_integrity(ev).ok
def test_pacelc_lock_chunks() -> None:
    sid=ChunkConfig(strategy=ChunkStrategy.agentic, chunk_size=1000, overlap=0).strategy_id()
    assert len(_chunks_from_lock(DOC_ID, sid, embed_model="text-embedding-3-small"))==38
