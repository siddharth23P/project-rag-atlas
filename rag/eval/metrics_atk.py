"""Classic ID-based retrieval metrics: Recall@k, Precision@k, MRR.

Primary gate for Phase 1 chunk ablation (RAGAS is secondary).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AtKScores:
    """Per-question @k scores. Undefined (None) only when gold set is empty."""

    recall_at_k: float | None
    precision_at_k: float | None
    mrr: float | None
    hits: int
    k: int
    n_relevant: int


def recall_at_k(relevant_ids: set[str], retrieved_ids: list[str], k: int) -> float | None:
    """Fraction of gold ids found in top-k. None if no gold ids."""
    if not relevant_ids:
        return None
    top = set(retrieved_ids[:k])
    return len(relevant_ids & top) / len(relevant_ids)


def precision_at_k(relevant_ids: set[str], retrieved_ids: list[str], k: int) -> float | None:
    """Fraction of top-k that are gold. None if k==0 or no gold ids."""
    if k <= 0 or not relevant_ids:
        return None
    top = retrieved_ids[:k]
    if not top:
        return 0.0
    return sum(1 for cid in top if cid in relevant_ids) / len(top)


def reciprocal_rank(
    relevant_ids: set[str],
    retrieved_ids: list[str],
    *,
    k: int | None = None,
) -> float | None:
    """1/rank of first hit within top-k (MRR@k); 0 if none; None if no gold ids.

    When ``k`` is set, only the first ``k`` retrieved ids are considered — a hit
    beyond rank ``k`` counts as a miss (0.0), matching Recall@k / Precision@k.
    """
    if not relevant_ids:
        return None
    ranked = retrieved_ids if k is None else retrieved_ids[:k]
    for i, cid in enumerate(ranked, start=1):
        if cid in relevant_ids:
            return 1.0 / i
    return 0.0


def score_atk(
    relevant_ids: list[str] | set[str],
    retrieved_ids: list[str],
    *,
    k: int,
) -> AtKScores:
    gold = set(relevant_ids)
    top = retrieved_ids[:k]
    hits = len(gold & set(top))
    return AtKScores(
        recall_at_k=recall_at_k(gold, retrieved_ids, k),
        precision_at_k=precision_at_k(gold, retrieved_ids, k),
        mrr=reciprocal_rank(gold, retrieved_ids, k=k),
        hits=hits,
        k=k,
        n_relevant=len(gold),
    )


def mean_ignore_none(values: list[float | None]) -> float | None:
    nums = [v for v in values if v is not None]
    if not nums:
        return None
    return sum(nums) / len(nums)
