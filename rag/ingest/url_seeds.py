"""Bounded seed URL lists for Wave E Batch 3 library docs (no open crawl)."""

from __future__ import annotations

from dataclasses import dataclass

from rag.models.document_meta import PaperType


@dataclass(frozen=True)
class UrlSeedSpec:
    slug: str
    title: str
    source_url: str
    seed_urls: tuple[str, ...]
    topics: tuple[str, ...]
    paper_type: PaperType
    abstract: str
    authors: tuple[str, ...] = ()


# Primary entry: https://docs.pydantic.dev/ (redirects to pydantic.dev/docs/).
# Keep this list short and explicit — never expand via link crawl.
PYDANTIC_DOCS = UrlSeedSpec(
    slug="pydantic-docs",
    title="Pydantic Validation Documentation (v2)",
    source_url="https://docs.pydantic.dev/",
    seed_urls=(
        "https://docs.pydantic.dev/latest/",
        "https://docs.pydantic.dev/latest/why/",
        "https://docs.pydantic.dev/latest/concepts/models/",
        "https://docs.pydantic.dev/latest/concepts/validators/",
        "https://docs.pydantic.dev/latest/concepts/fields/",
        "https://docs.pydantic.dev/latest/concepts/serialization/",
        "https://docs.pydantic.dev/latest/concepts/config/",
        "https://docs.pydantic.dev/latest/migration/",
    ),
    topics=("validation", "llm"),
    paper_type=PaperType.systems,
    abstract=(
        "Official Pydantic v2 validation documentation: models, validators, "
        "fields, serialization, configuration, and the v1→v2 migration guide."
    ),
    authors=("Samuel Colvin", "Pydantic team"),
)


URL_SEEDS: dict[str, UrlSeedSpec] = {
    PYDANTIC_DOCS.slug: PYDANTIC_DOCS,
}
