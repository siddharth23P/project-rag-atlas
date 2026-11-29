"""LLM-as-Judge (arxiv:2306.05685) lock + gold fixtures (no live OpenAI)."""
from __future__ import annotations
from rag.eval.integrity import load_locked_chunks, validate_eval_integrity
from rag.eval.loader import load_eval_set_for_doc
from rag.ingest.index_pipeline import _chunks_from_lock, load_meta
from rag.models.chunk import ChunkConfig, ChunkStrategy
from rag.models.document_meta import SourceType
from rag.models.eval_case import QuestionType

DOC_ID = "arxiv:2306.05685"
STRATEGY = "agentic_v1_c1000_o0_std"

def test_judge_meta() -> None:
    meta = load_meta(DOC_ID)
    assert meta.source == SourceType.arxiv
    assert meta.chunk_strategy_id == STRATEGY

def test_judge_gold_integrity() -> None:
    eval_set = load_eval_set_for_doc(DOC_ID)
    assert eval_set.human_approved
    assert any(q.question_type == QuestionType.multi_hop_within_doc for q in eval_set.questions)
    locked = load_locked_chunks(eval_set.doc_id, eval_set.chunk_strategy_id)
    report = validate_eval_integrity(eval_set)
    assert report.ok
    assert report.n_chunks == len(locked)

def test_judge_chunks_from_lock() -> None:
    sid = ChunkConfig(strategy=ChunkStrategy.agentic, chunk_size=1000, overlap=0).strategy_id()
    n = len(load_locked_chunks(DOC_ID, STRATEGY))
    chunks = _chunks_from_lock(DOC_ID, sid, embed_model="text-embedding-3-small")
    assert len(chunks) == n
