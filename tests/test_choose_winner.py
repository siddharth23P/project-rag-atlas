"""Ablation winner selection: R@5 → MRR → P@5."""

from __future__ import annotations

import pytest

from scripts.run_chunk_ablation import StrategyAblationRow, _score_tuple, choose_winner


def _row(
    sid: str,
    *,
    r5: float,
    mrr: float,
    p5: float,
    blocked: str | None = None,
) -> StrategyAblationRow:
    return StrategyAblationRow(
        chunk_strategy_id=sid,
        strategy="recursive",
        chunk_size=1000,
        overlap=0,
        chunk_count=10,
        points_upserted=10,
        n_questions=14,
        remap_unmatched=0,
        aggregate_atk={
            "k5": {
                "recall_at_k": r5,
                "mrr": mrr,
                "precision_at_k": p5,
            }
        },
        blocked=blocked,
    )


def test_recall_beats_mrr() -> None:
    rows = [
        _row("a", r5=0.9, mrr=0.99, p5=0.2),
        _row("b", r5=0.95, mrr=0.5, p5=0.1),
    ]
    assert choose_winner(rows).chunk_strategy_id == "b"


def test_mrr_tiebreak() -> None:
    rows = [
        _row("a", r5=0.9, mrr=0.7, p5=0.3),
        _row("b", r5=0.9, mrr=0.9, p5=0.1),
    ]
    assert choose_winner(rows).chunk_strategy_id == "b"


def test_blocked_rows_ignored() -> None:
    rows = [
        _row("blocked", r5=1.0, mrr=1.0, p5=1.0, blocked="no key"),
        _row("ok", r5=0.5, mrr=0.5, p5=0.5),
    ]
    assert choose_winner(rows).chunk_strategy_id == "ok"


def test_empty_raises() -> None:
    with pytest.raises(RuntimeError, match="No successful"):
        choose_winner([_row("x", r5=1, mrr=1, p5=1, blocked="no")])


def test_score_tuple_order() -> None:
    row = _row("x", r5=0.9, mrr=0.8, p5=0.2)
    assert _score_tuple(row) == (0.9, 0.8, 0.2)
