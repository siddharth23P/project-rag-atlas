"""Unit tests for classic ID-based @k metrics."""

from __future__ import annotations

import pytest

from rag.eval.metrics_atk import (
    mean_ignore_none,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    score_atk,
)


def test_empty_gold_returns_none() -> None:
    retrieved = ["a", "b"]
    assert recall_at_k(set(), retrieved, k=5) is None
    assert precision_at_k(set(), retrieved, k=5) is None
    assert reciprocal_rank(set(), retrieved) is None
    scores = score_atk([], retrieved, k=5)
    assert scores.recall_at_k is None
    assert scores.precision_at_k is None
    assert scores.mrr is None


def test_perfect_top_k_hit() -> None:
    gold = {"a", "b"}
    retrieved = ["a", "b", "c"]
    assert recall_at_k(gold, retrieved, k=2) == pytest.approx(1.0)
    assert precision_at_k(gold, retrieved, k=2) == pytest.approx(1.0)
    assert reciprocal_rank(gold, retrieved) == pytest.approx(1.0)
    scores = score_atk(gold, retrieved, k=2)
    assert scores.recall_at_k == pytest.approx(1.0)
    assert scores.precision_at_k == pytest.approx(1.0)
    assert scores.mrr == pytest.approx(1.0)


def test_miss_zero_scores() -> None:
    gold = {"z"}
    retrieved = ["a", "b", "c"]
    assert recall_at_k(gold, retrieved, k=3) == 0.0
    assert precision_at_k(gold, retrieved, k=3) == 0.0
    assert reciprocal_rank(gold, retrieved) == 0.0


def test_k_zero_precision_none() -> None:
    gold = {"a"}
    assert precision_at_k(gold, ["a"], k=0) is None


def test_mean_ignore_none() -> None:
    assert mean_ignore_none([None, None]) is None
    assert mean_ignore_none([1.0, None, 0.5]) == pytest.approx(0.75)
    assert mean_ignore_none([]) is None
