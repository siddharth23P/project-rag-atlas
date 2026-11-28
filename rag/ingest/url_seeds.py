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


# Primary catalog: https://langchain-ai.github.io/langgraph/ (meta-refresh stub).
# Content seeds are markdown endpoints on docs.langchain.com (bounded; no crawl).
LANGGRAPH_DOCS = UrlSeedSpec(
    slug="langgraph",
    title="LangGraph Documentation (official)",
    source_url="https://langchain-ai.github.io/langgraph/",
    seed_urls=(
        "https://docs.langchain.com/oss/python/langgraph/overview.md",
        "https://docs.langchain.com/oss/python/langgraph/quickstart.md",
        "https://docs.langchain.com/oss/python/langgraph/thinking-in-graph-api.md",
        "https://docs.langchain.com/oss/python/langgraph/graph-api.md",
        "https://docs.langchain.com/oss/python/langgraph/persistence.md",
        "https://docs.langchain.com/oss/python/langgraph/workflows-agents.md",
        "https://docs.langchain.com/oss/python/langgraph/interrupts.md",
    ),
    topics=("agents", "tool-use", "memory"),
    paper_type=PaperType.systems,
    abstract=(
        "LangGraph is a low-level orchestration framework and runtime for "
        "long-running, stateful agents. Official docs cover the Graph API, "
        "persistence, workflows vs agents, and human-in-the-loop interrupts."
    ),
    authors=("LangChain",),
)


URL_SEEDS: dict[str, UrlSeedSpec] = {
    PYDANTIC_DOCS.slug: PYDANTIC_DOCS,
    LANGGRAPH_DOCS.slug: LANGGRAPH_DOCS,
}
