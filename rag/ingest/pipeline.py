"""Sequential ingest pipeline: plan → resolve → fetch_meta → download → validate → write.

LangGraph is optional; this module is the source of truth and works without it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag.config.paths import (
    ensure_data_dirs,
    meta_path_for,
    pdf_path_for,
    receipt_path_for,
)
from rag.ingest.fetch import (
    ArxivMeta,
    doc_id_for_arxiv,
    download_pdf,
    fetch_arxiv_atom,
    normalize_arxiv_id,
)
from rag.ingest.metadata import build_document_meta, maybe_llm_enrich, write_metadata
from rag.ingest.parse import page_count
from rag.ingest.receipt import FetchReceipt, write_receipt
from rag.models.document_meta import DocumentMeta, PaperType


@dataclass
class IngestState:
    arxiv_id_raw: str
    arxiv_id: str = ""
    doc_id: str = ""
    arxiv_meta: ArxivMeta | None = None
    pdf_path: Path | None = None
    pdf_sha256: str = ""
    byte_size: int = 0
    pages: int | None = None
    meta: DocumentMeta | None = None
    meta_path: Path | None = None
    receipt_path: Path | None = None
    errors: list[str] = field(default_factory=list)
    # Optional rule-based defaults for Attention paper when no LLM
    seed_topics: list[str] | None = None
    seed_paper_type: PaperType | None = None


def plan(state: IngestState) -> IngestState:
    ensure_data_dirs()
    return state


def resolve_id(state: IngestState) -> IngestState:
    state.arxiv_id = normalize_arxiv_id(state.arxiv_id_raw)
    state.doc_id = doc_id_for_arxiv(state.arxiv_id)
    return state


def fetch_meta(state: IngestState) -> IngestState:
    state.arxiv_meta = fetch_arxiv_atom(state.arxiv_id)
    return state


def download(state: IngestState) -> IngestState:
    assert state.arxiv_meta is not None
    dest = pdf_path_for(state.doc_id)
    data, digest = download_pdf(state.arxiv_meta.pdf_url, dest)
    state.pdf_path = dest
    state.pdf_sha256 = digest
    state.byte_size = len(data)
    return state


def validate(state: IngestState) -> IngestState:
    assert state.pdf_path is not None and state.pdf_path.exists()
    assert state.pdf_sha256
    state.pages = page_count(state.pdf_path)
    return state


def write_artifacts(state: IngestState) -> IngestState:
    assert state.arxiv_meta is not None
    meta = build_document_meta(
        doc_id=state.doc_id,
        arxiv=state.arxiv_meta,
        pdf_sha256=state.pdf_sha256,
        page_count=state.pages,
        topics=state.seed_topics,
        paper_type=state.seed_paper_type,
    )
    meta = maybe_llm_enrich(meta, abstract=state.arxiv_meta.abstract)
    state.meta = meta
    state.meta_path = write_metadata(meta)

    receipt = FetchReceipt(
        doc_id=state.doc_id,
        arxiv_id=state.arxiv_id,
        pdf_url=state.arxiv_meta.pdf_url,
        pdf_path=str(state.pdf_path),
        pdf_sha256=state.pdf_sha256,
        byte_size=state.byte_size,
        notes=["validated_magic", "size_ok", f"pages={state.pages}"],
    )
    state.receipt_path = write_receipt(receipt)
    return state


def run_ingest(
    arxiv_id: str,
    *,
    seed_topics: list[str] | None = None,
    seed_paper_type: PaperType | None = None,
) -> IngestState:
    state = IngestState(
        arxiv_id_raw=arxiv_id,
        seed_topics=seed_topics,
        seed_paper_type=seed_paper_type,
    )
    for step in (plan, resolve_id, fetch_meta, download, validate, write_artifacts):
        state = step(state)
    return state


def run_ingest_langgraph(arxiv_id: str, **kwargs: Any) -> IngestState:
    """Same pipeline via LangGraph when installed; else sequential fallback."""
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError:
        return run_ingest(arxiv_id, **kwargs)

    from typing import TypedDict

    class _S(TypedDict, total=False):
        arxiv_id_raw: str
        seed_topics: list[str] | None
        seed_paper_type: str | None
        result: IngestState

    def _wrap(fn):
        def node(s: _S) -> _S:
            result = s.get("result")
            if result is None:
                pt = None
                if s.get("seed_paper_type"):
                    pt = PaperType(s["seed_paper_type"])
                result = IngestState(
                    arxiv_id_raw=s["arxiv_id_raw"],
                    seed_topics=s.get("seed_topics"),
                    seed_paper_type=pt,
                )
            s["result"] = fn(result)
            return s

        return node

    g = StateGraph(_S)
    g.add_node("plan", _wrap(plan))
    g.add_node("resolve_id", _wrap(resolve_id))
    g.add_node("fetch_meta", _wrap(fetch_meta))
    g.add_node("download", _wrap(download))
    g.add_node("validate", _wrap(validate))
    g.add_node("write_artifacts", _wrap(write_artifacts))
    g.add_edge(START, "plan")
    g.add_edge("plan", "resolve_id")
    g.add_edge("resolve_id", "fetch_meta")
    g.add_edge("fetch_meta", "download")
    g.add_edge("download", "validate")
    g.add_edge("validate", "write_artifacts")
    g.add_edge("write_artifacts", END)
    app = g.compile()

    pt = kwargs.get("seed_paper_type")
    out = app.invoke(
        {
            "arxiv_id_raw": arxiv_id,
            "seed_topics": kwargs.get("seed_topics"),
            "seed_paper_type": pt.value if isinstance(pt, PaperType) else pt,
        }
    )
    return out["result"]


# Silence unused path helpers for importers that expect them re-exported
__all__ = [
    "IngestState",
    "run_ingest",
    "run_ingest_langgraph",
    "meta_path_for",
    "pdf_path_for",
    "receipt_path_for",
]
