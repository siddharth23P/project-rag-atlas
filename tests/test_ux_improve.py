"""Unit tests for UX metrics + Decisions-gated improve loop (mocked)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from backend import ux_improve
from backend import ux_metrics
from backend import ux_pr_gate


@pytest.fixture()
def ux_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    root = tmp_path / "ux_metrics"
    monkeypatch.setattr(ux_metrics, "METRICS_DIR", root)
    return root


def test_record_and_aggregate(ux_tmp: Path) -> None:
    ux_metrics.seed_demo_events()
    agg = ux_metrics.aggregate_metrics()
    assert agg["session_count"] == 2
    proxies = agg["proxies"]
    assert proxies["sessions_completed"] == 1
    assert proxies["session_completion_rate"] == 0.5
    assert proxies["chapter_abandon_per_session"] == 0.5
    assert proxies["demo_engagement_count"] >= 1
    assert proxies["explicit_rating_avg"] == 2.0
    assert proxies["time_to_first_answer_ms_avg"] == 1800.0
    snap = ux_metrics.save_snapshot(agg)
    assert snap.is_file()


def test_unknown_event_rejected(ux_tmp: Path) -> None:
    with pytest.raises(ValueError):
        ux_metrics.record_event(event="not_a_real_event")


def test_pr_gate_requires_decision(ux_tmp: Path) -> None:
    assert ux_pr_gate.assert_merge_allowed(None) is False
    suggestion = ux_pr_gate.build_pr_suggestion(
        proposal={
            "title": "ux: clarify_cta on chapter",
            "patch": "clarify_cta",
            "ui_surface": "chapter",
            "backend_path": "/tutor/chapter",
            "summary_md": "Make advance clearer.",
            "files_hint": ["frontend/app.js"],
        }
    )
    assert suggestion["do_not_merge_without_decision"] is True
    assert suggestion["branch_name"].startswith("cursor/ux-")


def test_improve_cycle_dry_run_force(ux_tmp: Path) -> None:
    ux_metrics.seed_demo_events()
    result = ux_improve.run_improve_cycle(
        dry_run=True,
        force=True,
        skip_pr=False,
        use_graph=False,
    )
    assert result.get("health_detail")
    assert result.get("attribution")
    assert result.get("lever")
    assert result.get("proposal")
    assert result.get("pr_gate")
    assert result["status"] == "dry_run_complete"
    gate = result["pr_gate"]
    assert gate["silent_merge_forbidden"] is True
    assert gate["dry_run"] is True
    assert gate["merge_allowed"] is False
    assert gate["approved"] is False
    assert "decision_record_path" in gate
    path = Path(gate["decision_record_path"])
    assert path.is_file()
    payload = json.loads(path.read_text(encoding="utf-8"))
    decision = payload["decision"]
    assert decision["dry_run"] is True
    assert decision["heuristic"] is True
    assert decision["live_decisions"] is False
    assert decision["model"] == ux_pr_gate.DRY_RUN_MODEL
    assert decision["model"] != "gpt-6-luna"
    assert decision["approved"] is False
    assert decision["merge_allowed"] is False
    assert decision["silent_merge_forbidden"] is True
    # Dry-run / heuristic records must never authorize merge.
    assert ux_pr_gate.assert_merge_allowed(payload) is False


def test_improve_cycle_injected_decisions(ux_tmp: Path) -> None:
    ux_metrics.seed_demo_events()

    def decide(*, input: Any, questions: list[dict[str, Any]]) -> dict[str, Any]:
        answers: list[dict[str, Any]] = []
        for q in questions:
            name = q.get("name")
            qtype = q.get("type")
            if qtype == "predicate":
                if name == "healthy":
                    p = 0.2
                elif name in {"is_shallow_fix", "is_click_preference", "shallow_rejected"}:
                    p = 0.1
                else:
                    p = 0.85
                answers.append({"type": "predicate", "name": name, "probability": p})
            elif qtype == "choice":
                choices = q.get("choices") or []
                values = [c.get("value") for c in choices]
                prefer = {
                    "symptom": "high_retry",
                    "ui_surface": "chapter",
                    "backend_path": "/tutor/chapter",
                    "root_cause": "unaddressed_concept_gap",
                    "evidence_chain": "same_topic_miss_cluster",
                    "target": "both",
                    "patch": "focus_gap_topics",
                    "risk": "low",
                    "primary_file": "backend/tutor.py",
                    "acceptance": "retry_down",
                    "urgency": "high",
                }.get(str(name))
                if prefer and prefer in values:
                    value = prefer
                else:
                    value = values[0] if values else "unknown"
                answers.append(
                    {"type": "choice", "name": name, "choice": value, "confidence": 0.7}
                )
            else:
                answers.append({"type": "refusal", "name": name})
        return {"model": "gpt-6-luna", "answers": answers}

    result = ux_improve.run_improve_cycle(
        decision_fn=decide,
        force=False,
        skip_pr=False,
        use_graph=False,
    )
    assert result["healthy"] is False
    assert result["attribution"]["root_cause"] == "unaddressed_concept_gap"
    assert result["attribution"]["ready"] is True
    assert result["lever"]["patch"] == "focus_gap_topics"
    assert result["pr_gate"]["approved"] is True
    assert ux_pr_gate.assert_merge_allowed(
        json.loads(Path(result["pr_gate"]["decision_record_path"]).read_text())
    )


def test_shallow_click_preference_skipped(ux_tmp: Path) -> None:
    ux_metrics.seed_demo_events()

    def decide(*, input: Any, questions: list[dict[str, Any]]) -> dict[str, Any]:
        answers: list[dict[str, Any]] = []
        for q in questions:
            name = q.get("name")
            qtype = q.get("type")
            if qtype == "predicate":
                if name == "healthy":
                    p = 0.2
                elif name in {"is_click_preference", "is_shallow_fix"}:
                    p = 0.9
                elif name in {
                    "digs_past_symptom",
                    "blocks_learning",
                    "evidence_sufficient",
                    "root_cause_justified",
                }:
                    p = 0.1
                else:
                    p = 0.4
                answers.append({"type": "predicate", "name": name, "probability": p})
            elif qtype == "choice":
                choices = q.get("choices") or []
                values = [c.get("value") for c in choices]
                prefer = {
                    "symptom": "chapter_abandon",
                    "ui_surface": "chapter",
                    "backend_path": "/tutor/chapter",
                    "root_cause": "click_preference_not_root",
                    "evidence_chain": "insufficient_evidence",
                }.get(str(name))
                value = prefer if prefer in values else (values[0] if values else "unknown")
                answers.append(
                    {"type": "choice", "name": name, "choice": value, "confidence": 0.6}
                )
            else:
                answers.append({"type": "refusal", "name": name})
        return {"model": "gpt-6-luna", "answers": answers}

    result = ux_improve.run_improve_cycle(
        decision_fn=decide,
        force=True,
        use_graph=False,
    )
    assert result["status"] == "shallow_attribution_skip"
    assert "proposal" not in result or result.get("proposal") is None
    assert result["attribution"]["ready"] is False


def test_weekly_cli_receipt(ux_tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ux_metrics.seed_demo_events()
    from scripts import run_ux_improve as cli

    code = cli.main(["--weekly", "--dry-run", "--force"])
    assert code == 0
    runs = list((ux_tmp / "runs").glob("weekly_*.json"))
    assert runs, "weekly receipt should be written"
    receipt = json.loads(runs[-1].read_text(encoding="utf-8"))
    # Schema assert (PR #115 review nit): keep weekly receipts stable for CI/cron.
    required = {
        "kind",
        "created_at",
        "cadence",
        "dry_run",
        "force",
        "status",
        "healthy",
        "model",
        "pr_gate_approved",
        "decision_record_path",
        "silent_merge_forbidden",
        "note",
    }
    assert required <= set(receipt.keys()), f"missing receipt fields: {required - set(receipt)}"
    assert receipt["kind"] == "weekly_ux_improve"
    assert receipt["cadence"] == "weekly"
    assert receipt["dry_run"] is True
    assert receipt["force"] is True
    assert receipt["silent_merge_forbidden"] is True
    assert isinstance(receipt["created_at"], str) and "T" in receipt["created_at"]
    assert isinstance(receipt["status"], str) and receipt["status"]
    assert "never auto-merges" in str(receipt["note"]).lower()
    # Workflow stays read-only: receipt must never claim a silent merge path.
    assert receipt.get("merged") is None
    assert receipt.get("auto_merged") is not True


def test_weekly_dry_run_seed_cannot_authorize_merge(ux_tmp: Path) -> None:
    """Keyless Monday path (--weekly --dry-run --seed) must not mint a live gate."""
    from scripts import run_ux_improve as cli

    code = cli.main(["--weekly", "--dry-run", "--seed"])
    assert code == 0

    decisions = sorted((ux_tmp / "decisions").glob("pr_gate_*.json"))
    # Seeded proxies are unhealthy → cycle reaches a gate record.
    assert decisions, "expected a dry-run gate record from seeded unhealthy metrics"
    payload = json.loads(decisions[-1].read_text(encoding="utf-8"))
    decision = payload["decision"]
    assert decision["dry_run"] is True
    assert decision["heuristic"] is True
    assert decision["live_decisions"] is False
    assert decision["model"] == ux_pr_gate.DRY_RUN_MODEL
    assert decision["model"] != "gpt-6-luna"
    assert decision["approved"] is False
    assert decision["merge_allowed"] is False
    assert ux_pr_gate.assert_merge_allowed(payload) is False
    assert ux_pr_gate.assert_merge_allowed(None) is False

    # Even a tampered copy that flips approved/merge_allowed stays refused.
    forged = {
        "dry_run": True,
        "live_decisions": False,
        "decision": {
            **decision,
            "approved": True,
            "merge_allowed": True,
            "model": "gpt-6-luna",
            "dry_run": True,
            "heuristic": True,
            "live_decisions": False,
        },
    }
    assert ux_pr_gate.assert_merge_allowed(forged) is False


def test_healthy_noop(ux_tmp: Path) -> None:
    # One completed session, no abandons — should look healthy vs baseline.
    sid = "ok_sess"
    ux_metrics.record_event(
        event=ux_metrics.EVENT_SESSION_START, surface="boot", session_id=sid
    )
    ux_metrics.record_event(
        event=ux_metrics.EVENT_FIRST_ANSWER,
        surface="diagnostic",
        session_id=sid,
        value=900,
    )
    ux_metrics.record_event(
        event=ux_metrics.EVENT_SESSION_COMPLETE, surface="results", session_id=sid
    )
    ux_metrics.record_event(event=ux_metrics.EVENT_RATING, surface="results", session_id=sid, value=5)

    def decide(*, input: Any, questions: list[dict[str, Any]]) -> dict[str, Any]:
        answers = []
        for q in questions:
            name = q.get("name")
            if q.get("type") == "predicate":
                p = 0.9 if name == "healthy" else 0.1
                answers.append({"type": "predicate", "name": name, "probability": p})
            elif q.get("type") == "choice":
                values = [c.get("value") for c in (q.get("choices") or [])]
                answers.append(
                    {
                        "type": "choice",
                        "name": name,
                        "choice": values[0] if values else "unknown",
                        "confidence": 0.5,
                    }
                )
        return {"model": "gpt-6-luna", "answers": answers}

    result = ux_improve.run_improve_cycle(
        decision_fn=decide,
        force=False,
        use_graph=False,
    )
    assert result["status"] == "healthy_noop"
    assert "proposal" not in result or result.get("proposal") is None
