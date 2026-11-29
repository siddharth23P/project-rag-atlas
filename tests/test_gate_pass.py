"""Per-doc retrieval gate helper."""

from __future__ import annotations

from rag.eval.harness import GATE_R_AT_3, GATE_R_AT_5, gate_pass


def test_gate_pass_thresholds() -> None:
    assert GATE_R_AT_3 == 0.80
    assert GATE_R_AT_5 == 0.95
    ok = gate_pass(
        {
            "k3": {"recall_at_k": 0.80},
            "k5": {"recall_at_k": 0.95},
        }
    )
    assert ok["pass"] is True
    fail = gate_pass(
        {
            "k3": {"recall_at_k": 0.79},
            "k5": {"recall_at_k": 0.99},
        }
    )
    assert fail["pass"] is False
    assert fail["pass_r_at_3"] is False
