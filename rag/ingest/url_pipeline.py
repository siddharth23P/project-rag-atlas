"""Bounded URL-doc ingest: plan → fetch seeds → write text + DocumentMeta.v1."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from rag.config.paths import (
    REPO_ROOT,
    ensure_data_dirs,
    meta_path_for,
    raw_text_path_for,
    receipt_path_for,
)
from rag.ingest.fetch_url import UrlDocBundle, doc_id_for_url_slug, fetch_url_doc
from rag.ingest.metadata import build_url_document_meta, maybe_llm_enrich, write_metadata
from rag.ingest.receipt import FetchReceipt, write_receipt
from rag.models.document_meta import DocumentMeta, PaperType


@dataclass
class UrlIngestState:
    slug: str
    seed_urls: list[str]
    title: str
    source_url: str
    doc_id: str = ""
    bundle: UrlDocBundle | None = None
    text_path: Path | None = None
    content_sha256: str = ""
    byte_size: int = 0
    pages: int | None = None
    meta: DocumentMeta | None = None
    meta_path: Path | None = None
    receipt_path: Path | None = None
    abstract: str | None = None
    authors: list[str] = field(default_factory=list)
    seed_topics: list[str] | None = None
    seed_paper_type: PaperType | None = None
    errors: list[str] = field(default_factory=list)


def plan(state: UrlIngestState) -> UrlIngestState:
    ensure_data_dirs()
    return state


def resolve_id(state: UrlIngestState) -> UrlIngestState:
    state.doc_id = doc_id_for_url_slug(state.slug)
    return state


def download(state: UrlIngestState) -> UrlIngestState:
    dest = raw_text_path_for(state.doc_id)
    bundle = fetch_url_doc(
        doc_id=state.doc_id,
        seed_urls=state.seed_urls,
        title=state.title,
        source_url=state.source_url,
        dest_text=dest,
    )
    state.bundle = bundle
    state.text_path = dest
    state.content_sha256 = bundle.content_sha256
    state.byte_size = bundle.byte_size
    state.pages = len(bundle.pages)
    return state


def write_artifacts(state: UrlIngestState) -> UrlIngestState:
    assert state.bundle is not None
    abstract = state.abstract
    if abstract is None and state.bundle.pages:
        # First ~600 chars of first page as a stand-in abstract for enrichment.
        abstract = " ".join(state.bundle.pages[0].text.split())[:600]

    meta = build_url_document_meta(
        doc_id=state.doc_id,
        title=state.title,
        source_url=state.source_url,
        content_sha256=state.content_sha256,
        page_count=state.pages,
        abstract=abstract,
        authors=state.authors,
        topics=state.seed_topics,
        paper_type=state.seed_paper_type,
        related_papers=[],
        needs_human_edit=[],
    )
    # Optional LLM assist — library URL seeds already carry topics/paper_type.
    meta = maybe_llm_enrich(meta, abstract=abstract)
    if state.seed_topics is not None and state.seed_paper_type is not None:
        from rag.config.topics import normalize_topics

        meta = meta.model_copy(
            update={
                "topics": normalize_topics(list(state.seed_topics)),
                "paper_type": state.seed_paper_type,
                # No paper-graph related_papers for docs; drop enrich noise.
                "needs_human_edit": [],
            }
        )
    else:
        needs = [n for n in meta.needs_human_edit if n != "related_papers"]
        meta = meta.model_copy(update={"needs_human_edit": needs})

    state.meta = meta
    state.meta_path = write_metadata(meta)

    text_path = state.text_path
    assert text_path is not None
    try:
        rel_path = str(text_path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        rel_path = str(text_path)

    receipt = FetchReceipt(
        doc_id=state.doc_id,
        arxiv_id=None,
        pdf_url=state.source_url,
        pdf_path=rel_path,
        pdf_sha256=state.content_sha256,
        byte_size=state.byte_size,
        source="url",
        notes=[
            "source=url",
            "html_to_text",
            f"seed_pages={state.pages}",
            "no_crawl",
        ],
        seed_urls=list(state.seed_urls),
    )
    state.receipt_path = write_receipt(receipt)
    return state


def run_url_ingest(
    *,
    slug: str,
    seed_urls: list[str],
    title: str,
    source_url: str,
    abstract: str | None = None,
    authors: list[str] | None = None,
    seed_topics: list[str] | None = None,
    seed_paper_type: PaperType | None = None,
) -> UrlIngestState:
    state = UrlIngestState(
        slug=slug,
        seed_urls=seed_urls,
        title=title,
        source_url=source_url,
        abstract=abstract,
        authors=list(authors or []),
        seed_topics=seed_topics,
        seed_paper_type=seed_paper_type,
    )
    for step in (plan, resolve_id, download, write_artifacts):
        state = step(state)
    return state


__all__ = [
    "UrlIngestState",
    "run_url_ingest",
    "meta_path_for",
    "raw_text_path_for",
    "receipt_path_for",
]
