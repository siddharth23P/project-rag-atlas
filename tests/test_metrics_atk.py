"""Unit tests for classic ID-based @k metrics (MRR is MRR@k)."""

from __future__ import annotations

import pytest

from rag.eval.metrics_atk import (
    mean_ignore_none,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    score_atk,
)


def test_recall_precision_happy_path() -> None:
    gold = {"a", "b", "c"}
    retrieved = ["x", "a", "y", "b", "z"]
    assert recall_at_k(gold, retrieved, k=3) == pytest.approx(1 / 3)
    assert precision_at_k(gold, retrieved, k=3) == pytest.approx(1 / 3)
    assert recall_at_k(gold, retrieved, k=5) == pytest.approx(2 / 3)
    assert precision_at_k(gold, retrieved, k=5) == pytest.approx(2 / 5)


def test_empty_gold_returns_none() -> None:
    retrieved = ["a", "b"]
    assert recall_at_k(set(), retrieved, k=5) is None
    assert precision_at_k(set(), retrieved, k=5) is None
    assert reciprocal_rank(set(), retrieved, k=5) is None
    assert ndcg_at_k(set(), retrieved, k=5) is None
    scores = score_atk([], retrieved, k=5)
    assert scores.recall_at_k is None
    assert scores.precision_at_k is None
    assert scores.mrr is None
    assert scores.ndcg_at_k is None
    assert scores.n_relevant == 0


def test_ndcg_perfect_and_miss() -> None:
    gold = {"a", "b"}
    perfect = ["a", "b", "x"]
    assert ndcg_at_k(gold, perfect, k=2) == pytest.approx(1.0)
    miss = ["x", "y", "z"]
    assert ndcg_at_k(gold, miss, k=3) == 0.0
    scores = score_atk(gold, ["b", "x", "a"], k=3)
    assert scores.ndcg_at_k is not None
    assert 0.0 < scores.ndcg_at_k <= 1.0


def test_empty_retrieved_precision_and_mrr_zero() -> None:
    gold = {"a", "b"}
    assert recall_at_k(gold, [], k=5) == 0.0
    assert precision_at_k(gold, [], k=5) == 0.0
    assert reciprocal_rank(gold, [], k=5) == 0.0


def test_duplicate_gold_ids_set_collapse() -> None:
    # score_atk collapses duplicates via set(); denom is unique gold count.
    scores = score_atk(["a", "a", "b"], ["a", "x", "y"], k=3)
    assert scores.n_relevant == 2
    assert scores.recall_at_k == pytest.approx(0.5)
    assert scores.hits == 1


def test_mrr_is_at_k_not_full_list() -> None:
    """MRR@k: hit beyond rank k is a miss — per-k table must not be identical."""
    gold = {"hit"}
    # First gold hit at rank 5.
    retrieved = ["a", "b", "c", "d", "hit", "e"]
    assert reciprocal_rank(gold, retrieved, k=3) == 0.0
    assert reciprocal_rank(gold, retrieved, k=5) == pytest.approx(0.2)
    assert reciprocal_rank(gold, retrieved, k=10) == pytest.approx(0.2)
    # Unscoped (legacy) still sees the hit when k is omitted.
    assert reciprocal_rank(gold, retrieved) == pytest.approx(0.2)

    s3 = score_atk(gold, retrieved, k=3)
    s5 = score_atk(gold, retrieved, k=5)
    assert s3.mrr == 0.0
    assert s5.mrr == pytest.approx(0.2)


def test_mrr_first_hit_rank() -> None:
    gold = {"b"}
    retrieved = ["a", "b", "c"]
    assert reciprocal_rank(gold, retrieved, k=3) == pytest.approx(0.5)


def test_mean_ignore_none() -> None:
    assert mean_ignore_none([None, None]) is None
    assert mean_ignore_none([1.0, None, 0.5]) == pytest.approx(0.75)
    assert mean_ignore_none([]) is None
