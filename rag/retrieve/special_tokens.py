"""Extract gated \"special unique tokens\" for lexical retrieval (C1).

Lexical fires only when the query yields non-empty specials; general conceptual
queries skip the lexical branch so dense ranking is not wrecked by common jargon.
"""

from __future__ import annotations

import re

# High-frequency ML / systems jargon — never promote these alone into lexical.
_COMMON_BLOCKLIST = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "are",
        "was",
        "were",
        "been",
        "have",
        "has",
        "had",
        "not",
        "but",
        "what",
        "when",
        "where",
        "which",
        "who",
        "how",
        "why",
        "model",
        "models",
        "attention",
        "transformer",
        "transformers",
        "loss",
        "training",
        "inference",
        "latency",
        "paper",
        "method",
        "approach",
        "using",
        "based",
        "data",
        "learning",
        "language",
        "neural",
        "network",
        "networks",
        "layer",
        "layers",
        "token",
        "tokens",
        "embedding",
        "embeddings",
        "vector",
        "vectors",
        "query",
        "queries",
        "context",
        "performance",
        "results",
        "section",
        "figure",
        "table",
        "et",
        "al",
        "see",
        "also",
        "into",
        "over",
        "under",
        "than",
        "then",
        "such",
        "each",
        "both",
        "same",
        "other",
        "more",
        "most",
        "some",
        "any",
        "all",
        "can",
        "may",
        "will",
        "use",
        "used",
        "using",
    }
)

_CAMEL = re.compile(r"\b[A-Z][a-z]+(?:[A-Z][a-zA-Z0-9]+)+\b")
# HTTPException / JSONSchema-style identifiers
_ACRONYM_PASCAL = re.compile(r"\b[A-Z]{2,}[a-z][A-Za-z0-9]*\b")
_UPPER_SNAKE = re.compile(r"\b[A-Z][A-Z0-9]+(?:_[A-Z0-9]+)+\b")
_SNAKE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+){1,}\b")
_DOTTED = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b")
_ARXIV = re.compile(r"\barxiv:\d{4}\.\d{4,5}(?:v\d+)?\b", re.IGNORECASE)
_CVE = re.compile(r"\bCVE-\d{4}-\d{4,}\b", re.IGNORECASE)
_HEX_ID = re.compile(r"\b[0-9a-f]{8,}\b", re.IGNORECASE)
# Require a letter + digit so bare year fragments (2309) are not tokens.
_CODEY = re.compile(
    r"\b(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)"
    r"[A-Za-z][A-Za-z0-9_-]*\d[A-Za-z0-9_-]*\b"
)
_PROPER = re.compile(r"\b[A-Z][a-z]{2,}(?:[A-Z][a-z0-9]+)*\b")
_ALLCAPS = re.compile(r"\b[A-Z]{2,12}\b")
# Standalone HTTP-ish status codes only (not years embedded in arxiv ids).
_STATUS = re.compile(r"\b[1-5]\d{2}\b")


def _norm(tok: str) -> str:
    """Canonical form for KEYWORD MatchAny (casefold)."""
    return tok.strip().casefold()


def extract_special_tokens(text: str, *, limit: int = 64) -> list[str]:
    """Return ordered unique special tokens from ``text`` (casefold, stable, capped).

    Casefolding makes Qdrant KEYWORD ``MatchAny`` reliable across query/index.
    """
    if not text or not text.strip():
        return []
    found: list[str] = []
    seen: set[str] = set()

    def add(raw: str) -> None:
        tok = _norm(raw)
        if not tok or len(tok) < 2:
            return
        if tok in _COMMON_BLOCKLIST or tok in seen:
            return
        # Drop pure digits unless length suggests an error/status code.
        if tok.isdigit() and len(tok) not in {3, 4}:
            return
        seen.add(tok)
        found.append(tok)

    for rx in (
        _ARXIV,
        _CVE,
        _CAMEL,
        _ACRONYM_PASCAL,
        _UPPER_SNAKE,
        _DOTTED,
        _SNAKE,
        _ALLCAPS,
        _PROPER,
        _CODEY,
        _HEX_ID,
        _STATUS,
    ):
        for m in rx.finditer(text):
            add(m.group(0))
            if len(found) >= limit:
                return found
    return found


def score_token_overlap(query_specials: list[str], chunk_specials: list[str]) -> float:
    """Overlap score: count of query specials present in chunk (casefold)."""
    if not query_specials or not chunk_specials:
        return 0.0
    hay = {_norm(t) for t in chunk_specials if t}
    return float(sum(1 for t in query_specials if _norm(t) in hay))