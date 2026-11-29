"""MapReduce OSDI04 (url:mapreduce-osdi04) lock + gold fixtures."""
from __future__ import annotations
from rag.eval.integrity import load_locked_chunks, validate_eval_integrity
from rag.eval.loader import load_eval_set_for_doc
from rag.ingest.index_pipeline import _chunks_from_lock, load_meta
from rag.ingest.oa_pdf_seeds import MAPREDUCE_OSDI04, doc_id_for_oa_pdf_slug
from rag.models.chunk import ChunkConfig, ChunkStrategy
from rag.models.document_meta import SourceType
from rag.models.eval_case import QuestionType
DOC_ID="url:mapreduce-osdi04"; STRATEGY="agentic_v1_c1000_o0_std"
def test_mapreduce_meta() -> None:
    assert doc_id_for_oa_pdf_slug("mapreduce-osdi04")==DOC_ID
    meta=load_meta(DOC_ID)
    assert meta.source==SourceType.url and meta.chunk_strategy_id==STRATEGY and meta.page_count==13
    assert "distributed" in meta.topics
def test_mapreduce_gold() -> None:
    ev=load_eval_set_for_doc(DOC_ID)
    assert ev.human_approved and any(q.question_type==QuestionType.multi_hop_within_doc for q in ev.questions)
    locked=load_locked_chunks(DOC_ID, STRATEGY); assert len(locked)==80
    assert validate_eval_integrity(ev).ok
def test_mapreduce_lock_chunks() -> None:
    sid=ChunkConfig(strategy=ChunkStrategy.agentic, chunk_size=1000, overlap=0).strategy_id()
    assert len(_chunks_from_lock(DOC_ID, sid, embed_model="text-embedding-3-small"))==80
