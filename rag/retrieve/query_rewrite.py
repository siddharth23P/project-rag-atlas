"""Query rewrite / multi-query helpers (E3) — query-time only, no index change."""

from __future__ import annotations

import json
import re
from typing import Any

from openai import OpenAI

from rag.config import get_settings
from rag.ingest.embed import require_openai_api_key


_REWRITE_SYSTEM = (
    "You rewrite search queries for a research-paper / systems-docs RAG index. "
    "Expand acronyms, add paper-specific terms, and keep entity names. "
    "Return ONLY a JSON array of strings (rewrites). No prose."
)


def rewrite_queries(
    query: str,
    *,
    n: int = 2,
    model: str | None = None,
    client: OpenAI | None = None,
) -> list[str]:
    """Return up to ``n`` focused rewrites (excludes the original query)."""
    n = max(0, int(n))
    if n == 0 or not (query or "").strip():
        return []
    settings = get_settings()
    openai = client or OpenAI(api_key=require_openai_api_key())
    use_model = model or settings.openai_chat_model
    resp = openai.chat.completions.create(
        model=use_model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": _REWRITE_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Produce {n} alternative search queries for:\n{query.strip()}\n"
                    'Example format: ["rewrite one", "rewrite two"]'
                ),
            },
        ],
    )
    raw = (resp.choices[0].message.content or "").strip()
    parsed = _parse_string_list(raw)
    out: list[str] = []
    seen = {query.strip().casefold()}
    for item in parsed:
        s = str(item).strip()
        if not s or s.casefold() in seen:
            continue
        seen.add(s.casefold())
        out.append(s)
        if len(out) >= n:
            break
    return out


def _parse_string_list(raw: str) -> list[Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for key in ("rewrites", "queries", "alternatives"):
                if isinstance(data.get(key), list):
                    return data[key]
    except json.JSONDecodeError:
        pass
    # Fallback: split non-empty lines, strip bullets/numbers.
    lines: list[str] = []
    for line in text.splitlines():
        s = re.sub(r"^\s*[-*\d.)]+\s*", "", line).strip().strip('"')
        if s:
            lines.append(s)
    return lines
