"""C2 specials-only sparse vector helpers (no dense re-embed).

Index/query bag is gated ``special_tokens`` only — never full-question BM25.
Indices are stable SHA1→u32 hashes so backfill and query stay aligned.
"""

from __future__ import annotations

import hashlib
from typing import Any

from qdrant_client.http import models as qm

from rag.retrieve.special_tokens import extract_special_tokens


SPARSE_VECTOR_NAME = "lexical"


def token_index(token: str) -> int:
    """Map a special token to a positive sparse index (< 2**31)."""
    digest = hashlib.sha1(token.strip().casefold().encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def specials_to_sparse(
    specials: list[str],
    *,
    weight: float = 1.0,
) -> qm.SparseVector | None:
    """Build a specials-only sparse vector; empty specials → None."""
    if not specials:
        return None
    # Collapse duplicate indices (same token / hash collision) by summing weights.
    acc: dict[int, float] = {}
    for tok in specials:
        if not tok:
            continue
        idx = token_index(str(tok))
        acc[idx] = acc.get(idx, 0.0) + float(weight)
    if not acc:
        return None
    indices = sorted(acc.keys())
    values = [acc[i] for i in indices]
    return qm.SparseVector(indices=indices, values=values)


def sparse_from_payload(payload: dict[str, Any]) -> qm.SparseVector | None:
    """Prefer payload ``special_tokens``; else extract from title+text."""
    specials = list(payload.get("special_tokens") or [])
    if not specials:
        title = payload.get("title") or ""
        text = payload.get("text") or ""
        ctx = payload.get("chunk_context") or ""
        specials = extract_special_tokens(f"{title}\n{ctx}\n{text}")
    return specials_to_sparse(specials)


def sparse_from_query(query: str) -> qm.SparseVector | None:
    return specials_to_sparse(extract_special_tokens(query))
