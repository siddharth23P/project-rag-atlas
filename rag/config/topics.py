"""Controlled topics vocabulary for DocumentMeta.v1 filters.

Extend only by editing this module — never free-text LLM topics into filters
without normalizing against TOPICS.
"""

from __future__ import annotations

TOPICS: frozenset[str] = frozenset(
    {
        "transformers",
        "attention",
        "llm",
        "lora",
        "qlora",
        "quantization",
        "ssm",
        "mamba",
        "agents",
        "tool-use",
        "memory",
        "rag",
        "long-context",
        "eval",
        # Wave E Batch 3 library docs (Pydantic / FastAPI / similar)
        "validation",
        # Wave E Batch 6A — containers / runtime
        "containers",
        "kubernetes",
        "databases",
        "distributed",
        # Wave E Batch 6B — RPC / networking
        "networking",
        # Wave E Batch 6D — OWASP Top Ten / cheat sheets
        "security",
        # Wave E Batch 6D — Prometheus + OpenTelemetry
        "observability",

        # Wave E Batch 6D — Python concurrency stdlib
        "concurrency",
        # Wave E Batch 6D — CI/CD docs (GitHub Actions + pytest)
        "cicd",
    }
)


def normalize_topics(raw: list[str] | None) -> list[str]:
    """Keep only vocab members; preserve stable sorted order."""
    if not raw:
        return []
    kept = {t.strip().lower() for t in raw if t and t.strip().lower() in TOPICS}
    return sorted(kept)
