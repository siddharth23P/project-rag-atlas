"""Build and write DocumentMeta.v1 JSON (human-lock aware)."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from rag.config.paths import meta_path_for
from rag.config.topics import normalize_topics
from rag.ingest.fetch import ArxivMeta
from rag.models.document_meta import (
    DocumentMeta,
    PaperType,
    RelatedPaper,
    SourceType,
)


def build_document_meta(
    *,
    doc_id: str,
    arxiv: ArxivMeta,
    pdf_sha256: str,
    page_count: int | None,
    topics: list[str] | None = None,
    paper_type: PaperType | None = None,
    related_papers: list[RelatedPaper] | None = None,
    needs_human_edit: list[str] | None = None,
) -> DocumentMeta:
    topics_n = normalize_topics(topics)
    needs = list(needs_human_edit or [])
    if not topics_n and "topics" not in needs:
        needs.append("topics")
    if paper_type is None and "paper_type" not in needs:
        needs.append("paper_type")
    if not related_papers and "related_papers" not in needs:
        needs.append("related_papers")

    return DocumentMeta(
        doc_id=doc_id,
        title=arxiv.title,
        authors=arxiv.authors,
        published_date=arxiv.published_date,
        source=SourceType.arxiv,
        source_url=arxiv.source_url,
        abstract=arxiv.abstract,
        topics=topics_n,
        paper_type=paper_type,
        related_papers=related_papers or [],
        language="en",
        page_count=page_count,
        pdf_sha256=pdf_sha256,
        ingested_at=datetime.now(timezone.utc),
        chunk_strategy_id="",
        human_locked=False,
        needs_human_edit=needs,
    )


def build_url_document_meta(
    *,
    doc_id: str,
    title: str,
    source_url: str,
    content_sha256: str,
    page_count: int | None,
    abstract: str | None = None,
    authors: list[str] | None = None,
    topics: list[str] | None = None,
    paper_type: PaperType | None = None,
    related_papers: list[RelatedPaper] | None = None,
    needs_human_edit: list[str] | None = None,
) -> DocumentMeta:
    """Build DocumentMeta.v1 for allowlisted HTTPS docs (``source=url``).

    ``pdf_sha256`` stores the SHA-256 of the concatenated raw text artifact
    (schema field name frozen; content is not necessarily a PDF).
    """
    topics_n = normalize_topics(topics)
    needs = list(needs_human_edit or [])
    if not topics_n and "topics" not in needs:
        needs.append("topics")
    if paper_type is None and "paper_type" not in needs:
        needs.append("paper_type")
    if related_papers is None and "related_papers" not in needs:
        needs.append("related_papers")

    return DocumentMeta(
        doc_id=doc_id,
        title=title,
        authors=list(authors or []),
        published_date=None,
        source=SourceType.url,
        source_url=source_url,
        abstract=abstract,
        topics=topics_n,
        paper_type=paper_type,
        related_papers=list(related_papers or []),
        language="en",
        page_count=page_count,
        pdf_sha256=content_sha256,
        ingested_at=datetime.now(timezone.utc),
        chunk_strategy_id="",
        human_locked=False,
        needs_human_edit=needs,
    )


def write_metadata(meta: DocumentMeta, path: Path | None = None) -> Path:
    """Write meta JSON; refuse silent overwrite when human_locked is true."""
    out = path or meta_path_for(meta.doc_id)
    out.parent.mkdir(parents=True, exist_ok=True)

    if out.exists():
        existing = json.loads(out.read_text(encoding="utf-8"))
        if existing.get("human_locked"):
            raise RuntimeError(
                f"Refusing to overwrite human-locked metadata: {out}. "
                "Clear human_locked or edit manually."
            )

    out.write_text(
        json.dumps(meta.to_json_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out


def maybe_llm_enrich(
    meta: DocumentMeta,
    *,
    abstract: str | None,
) -> DocumentMeta:
    """Draft topics/paper_type/related_papers via OpenAI if OPENAI_API_KEY is set.

    Otherwise leave fields minimal and mark needs_human_edit.
    """
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return meta

    try:
        from rag.ingest.llm_enrich import enrich_with_openai

        return enrich_with_openai(meta, abstract=abstract, api_key=api_key)
    except Exception as exc:  # noqa: BLE001 — fall back to rule fields
        needs = list(meta.needs_human_edit)
        for field in ("topics", "paper_type", "related_papers"):
            if field not in needs:
                needs.append(field)
        return meta.model_copy(
            update={
                "needs_human_edit": needs + [f"llm_enrich_failed:{type(exc).__name__}"]
            }
        )
