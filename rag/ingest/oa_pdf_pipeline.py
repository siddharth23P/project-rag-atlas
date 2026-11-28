"""Allowlisted OA PDF ingest: download → validate → DocumentMeta.v1 (source=url)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from rag.config.paths import ensure_data_dirs, meta_path_for, pdf_path_for, receipt_path_for
from rag.config.topics import normalize_topics
from rag.ingest.fetch import download_pdf
from rag.ingest.metadata import write_metadata
from rag.ingest.oa_pdf_seeds import OaPdfSeedSpec, doc_id_for_oa_pdf_slug
from rag.ingest.parse import page_count
from rag.ingest.receipt import FetchReceipt, write_receipt
from rag.models.document_meta import DocumentMeta, SourceType


@dataclass
class OaPdfIngestState:
    slug: str
    spec: OaPdfSeedSpec
    doc_id: str = ""
    pdf_path: Path | None = None
    pdf_sha256: str = ""
    byte_size: int = 0
    pages: int | None = None
    meta: DocumentMeta | None = None
    meta_path: Path | None = None
    receipt_path: Path | None = None
    errors: list[str] = field(default_factory=list)


def run_ingest_oa_pdf(spec: OaPdfSeedSpec) -> OaPdfIngestState:
    ensure_data_dirs()
    state = OaPdfIngestState(slug=spec.slug, spec=spec)
    state.doc_id = doc_id_for_oa_pdf_slug(spec.slug)
    dest = pdf_path_for(state.doc_id)
    data, digest = download_pdf(spec.pdf_url, dest)
    state.pdf_path = dest
    state.pdf_sha256 = digest
    state.byte_size = len(data)
    state.pages = page_count(dest)

    topics = normalize_topics(list(spec.topics))
    needs: list[str] = ["related_papers"]
    if not topics:
        needs.append("topics")

    meta = DocumentMeta(
        doc_id=state.doc_id,
        title=spec.title,
        authors=list(spec.authors),
        published_date=spec.published_date,
        source=SourceType.url,
        source_url=spec.source_url,
        abstract=spec.abstract,
        topics=topics,
        paper_type=spec.paper_type,
        related_papers=[],
        language="en",
        page_count=state.pages,
        pdf_sha256=digest,
        ingested_at=datetime.now(timezone.utc),
        chunk_strategy_id="",
        human_locked=False,
        needs_human_edit=needs,
    )
    state.meta = meta
    state.meta_path = write_metadata(meta)

    receipt = FetchReceipt(
        doc_id=state.doc_id,
        arxiv_id=None,
        pdf_url=spec.pdf_url,
        pdf_path=str(state.pdf_path),
        pdf_sha256=digest,
        byte_size=state.byte_size,
        source="url",
        notes=[
            "oa_pdf",
            "validated_magic",
            "size_ok",
            f"pages={state.pages}",
            "no_crawl",
            "usenix_osdi22",
        ],
        seed_urls=[spec.pdf_url],
    )
    state.receipt_path = write_receipt(receipt)
    return state
