"""Reciprocal Rank Fusion (RRF) over ranked hit lists."""

from __future__ import annotations

from typing import Any


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    *,
    k: int = 60,
    id_key: str = "chunk_id",
) -> list[dict[str, Any]]:
    """Fuse ranked lists with RRF. Higher fused score = better.

    Hits missing ``id_key`` are skipped. First occurrence of a chunk wins for
    payload/fields; ``score`` is replaced with the RRF total. Original per-list
    ranks are not preserved on the output dict beyond the fused score.
    """
    if k <= 0:
        raise ValueError("k must be > 0")
    scores: dict[str, float] = {}
    best: dict[str, dict[str, Any]] = {}
    for hits in ranked_lists:
        for rank, hit in enumerate(hits, start=1):
            cid = hit.get(id_key)
            if cid is None or cid == "":
                continue
            key = str(cid)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            if key not in best:
                best[key] = dict(hit)
    ordered = sorted(scores.keys(), key=lambda c: (-scores[c], c))
    out: list[dict[str, Any]] = []
    for cid in ordered:
        row = best[cid]
        row["score"] = scores[cid]
        row["fuse"] = "rrf"
        out.append(row)
    return out
