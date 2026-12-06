"""Decisions-gated PR workflow helper for UX self-improvement.

Creates a branch/PR *suggestion* record and requires a ``gpt-6-luna`` Decisions
approve/reject answer before any merge automation may proceed. Never merges.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

from backend import ux_metrics
from backend.tutor import DECISIONS_MODEL, create_decision
from rag.observability.langfuse_tracing import traced_span

# Keep in sync with backend.ux_improve.UX_IMPROVE_PROTOCOL (duplicated to avoid
# circular import: improve → pr_gate → improve).
_UX_GATE_PROTOCOL = (
    "ATLAS UX self-improvement gate. Separate from the learning tutor. "
    "Approve only scoped UX/tutor UI-backend fixes. Never flip formal retrieve "
    "defaults or re-embed locked docs. No silent merges — decision record required."
)

DecisionFn = Callable[..., dict[str, Any]]

# Merge automation MUST check this — silent merges are forbidden.
GATE_REQUIRED = True


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slug(text: str, *, max_len: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return (s or "ux-improve")[:max_len].rstrip("-")


def _answers_by_name(decision: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for ans in decision.get("answers") or []:
        if isinstance(ans, dict) and ans.get("name"):
            out[str(ans["name"])] = ans
    return out


def build_pr_suggestion(
    *,
    proposal: dict[str, Any],
    attribution: dict[str, Any] | None = None,
    lever: dict[str, Any] | None = None,
    metrics_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a branch + PR body suggestion (does not push or open a PR)."""
    patch = str(proposal.get("patch") or "ux-tweak")
    surface = str(
        proposal.get("ui_surface")
        or (attribution or {}).get("ui_surface")
        or "unknown"
    )
    branch = f"cursor/ux-{_slug(patch)}-{_slug(surface)}-cb16"
    title = str(proposal.get("title") or f"ux: {patch} ({surface})")
    body = "\n".join(
        [
            "## UX self-improvement (Decisions-gated)",
            "",
            "Parallel loop — not the learning tutor path. **No silent merges.**",
            "",
            "### Attribution",
            f"- UI surface: `{surface}`",
            f"- Backend path: `{(attribution or {}).get('backend_path') or proposal.get('backend_path')}`",
            f"- Lever: target=`{(lever or {}).get('target') or proposal.get('target')}`, "
            f"patch=`{(lever or {}).get('patch') or patch}`",
            "",
            "### Metrics snapshot (proxies)",
            "```json",
            json.dumps(metrics_summary or {}, indent=2),
            "```",
            "",
            "### Proposal",
            str(proposal.get("summary_md") or "(no summary)"),
            "",
            "### Files hint",
            ", ".join(f"`{f}`" for f in (proposal.get("files_hint") or [])) or "_n/a_",
            "",
            "### Gate",
            "Merge automation must load the Decisions approve record under "
            "`data/ux_metrics/decisions/` — reject if missing or `approved=false`.",
        ]
    )
    return {
        "suggestion_id": str(uuid.uuid4()),
        "created_at": _utc_now(),
        "branch_name": branch,
        "base_branch_hint": "cursor/adaptive-rag-tutor-97a1",
        "stack_on_hint": 113,
        "title": title,
        "body": body,
        "files_hint": list(proposal.get("files_hint") or []),
        "do_not_merge_without_decision": True,
    }


def decide_pr_approval(
    *,
    suggestion: dict[str, Any],
    proposal: dict[str, Any],
    health: dict[str, Any] | None = None,
    attribution: dict[str, Any] | None = None,
    lever: dict[str, Any] | None = None,
    decision_fn: DecisionFn | None = None,
) -> dict[str, Any]:
    """POST /v1/decisions — approve or reject the suggested PR (gpt-6-luna only)."""
    body = (
        "Approve or reject this ATLAS UX improvement PR suggestion. "
        "Reject if attribution is weak, the patch is out of scope (retrieve "
        "defaults / re-embed), or risk outweighs benefit.\n\n"
        f"SUGGESTION:\n{json.dumps({k: suggestion.get(k) for k in ('branch_name', 'title', 'files_hint')}, indent=2)}\n\n"
        f"PROPOSAL:\n{json.dumps({k: proposal.get(k) for k in ('target', 'patch', 'ui_surface', 'backend_path', 'summary_md')}, indent=2)}\n\n"
        f"HEALTH:\n{json.dumps((health or {}).get('concerns') or {}, indent=2)}\n\n"
        f"ATTRIBUTION:\n{json.dumps(attribution or {}, indent=2, default=str)}\n\n"
        f"LEVER:\n{json.dumps(lever or {}, indent=2, default=str)}\n"
    )
    decide = decision_fn or create_decision
    questions = [
        {
            "id": "approve",
            "name": "approve",
            "type": "predicate",
            "statement": (
                "Approve opening/merging this UX improvement PR after human/CI review. "
                "False means reject — do not merge."
            ),
        },
        {
            "id": "scope_ok",
            "name": "scope_ok",
            "type": "predicate",
            "statement": (
                "The change stays in UX/tutor UI-backend scope and does not flip "
                "formal retrieve defaults or re-embed locked docs."
            ),
        },
        {
            "id": "risk",
            "name": "risk",
            "type": "choice",
            "question": "What is the residual risk if this ships?",
            "choices": [
                {"value": "low", "description": "Small reversible UX tweak"},
                {"value": "medium", "description": "Noticeable flow change; needs CI + spot check"},
                {"value": "high", "description": "Risky; prefer reject or redesign"},
            ],
        },
    ]
    with traced_span(
        "ux.pr_gate",
        trace_name="ux-pr-gate",
        tags=["ux", "decisions", "pr-gate"],
        metadata={"model": DECISIONS_MODEL, "branch": suggestion.get("branch_name")},
        input={"title": suggestion.get("title")},
    ) as span:
        decision = decide(
            input=[
                {"role": "system", "content": _UX_GATE_PROTOCOL},
                {"role": "user", "content": body},
            ],
            questions=questions,
        )
        by_name = _answers_by_name(decision)
        approve_ans = by_name.get("approve") or {}
        try:
            approve_p = float(approve_ans.get("probability") or 0.0)
        except (TypeError, ValueError):
            approve_p = 0.0
        scope_ans = by_name.get("scope_ok") or {}
        try:
            scope_p = float(scope_ans.get("probability") or 0.0)
        except (TypeError, ValueError):
            scope_p = 0.0
        risk_ans = by_name.get("risk") or {}
        risk = str(risk_ans.get("choice") or "medium")
        approved = approve_p >= 0.5 and scope_p >= 0.5 and risk != "high"
        record = {
            "decision_id": str(uuid.uuid4()),
            "created_at": _utc_now(),
            "model": DECISIONS_MODEL,
            "suggestion_id": suggestion.get("suggestion_id"),
            "branch_name": suggestion.get("branch_name"),
            "approved": approved,
            "approve_probability": approve_p,
            "scope_ok_probability": scope_p,
            "risk": risk,
            "raw_answers": by_name,
            "gate_required": GATE_REQUIRED,
            "merge_allowed": bool(approved),  # still needs human/CI — never silent
            "silent_merge_forbidden": True,
        }
        span.update(output={"approved": approved, "risk": risk})
    return record


def persist_decision_record(record: dict[str, Any], suggestion: dict[str, Any]) -> Any:
    """Write decision + suggestion JSON under data/ux_metrics/decisions/."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    sid = str(record.get("decision_id") or uuid.uuid4())[:8]
    path = ux_metrics.decisions_dir() / f"pr_gate_{stamp}_{sid}.json"
    payload = {
        "decision": record,
        "suggestion": suggestion,
        "note": "Merge automation must require decision.approved==true; no silent merges.",
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def suggest_and_gate(
    *,
    proposal: dict[str, Any],
    health: dict[str, Any] | None = None,
    attribution: dict[str, Any] | None = None,
    lever: dict[str, Any] | None = None,
    metrics_summary: dict[str, Any] | None = None,
    decision_fn: DecisionFn | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Create PR suggestion + Decisions approve/reject record."""
    suggestion = build_pr_suggestion(
        proposal=proposal,
        attribution=attribution,
        lever=lever,
        metrics_summary=metrics_summary,
    )
    if dry_run and decision_fn is None:
        record = {
            "decision_id": str(uuid.uuid4()),
            "created_at": _utc_now(),
            "model": DECISIONS_MODEL,
            "suggestion_id": suggestion["suggestion_id"],
            "branch_name": suggestion["branch_name"],
            "approved": False,
            "approve_probability": 0.0,
            "scope_ok_probability": 1.0,
            "risk": "medium",
            "raw_answers": {},
            "gate_required": GATE_REQUIRED,
            "merge_allowed": False,
            "silent_merge_forbidden": True,
            "dry_run": True,
        }
    else:
        record = decide_pr_approval(
            suggestion=suggestion,
            proposal=proposal,
            health=health,
            attribution=attribution,
            lever=lever,
            decision_fn=decision_fn,
        )
    path = persist_decision_record(record, suggestion)
    return {
        "suggestion": suggestion,
        "decision": record,
        "decision_record_path": str(path),
        "approved": bool(record.get("approved")),
        "merge_allowed": bool(record.get("merge_allowed")),
        "silent_merge_forbidden": True,
        "how_to_proceed": (
            "If approved: create branch from suggestion.branch_name, implement "
            "proposal.files_hint, open PR stacked on #113, attach decision record. "
            "Human/CI merge only — never auto-merge without this record."
            if record.get("approved")
            else "Rejected by Decisions — do not merge; revise proposal or gather metrics."
        ),
    }


def load_latest_decision() -> dict[str, Any] | None:
    """Return the newest PR gate decision payload, if any."""
    d = ux_metrics.decisions_dir()
    files = sorted(d.glob("pr_gate_*.json"))
    if not files:
        return None
    try:
        return json.loads(files[-1].read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def assert_merge_allowed(decision_payload: dict[str, Any] | None = None) -> bool:
    """Return True only when an explicit Decisions approve record exists.

    Callers that automate merges MUST call this; returning False means abort.
    """
    payload = decision_payload if decision_payload is not None else load_latest_decision()
    if not payload:
        return False
    decision = payload.get("decision") if isinstance(payload.get("decision"), dict) else payload
    if not isinstance(decision, dict):
        return False
    if decision.get("silent_merge_forbidden") is False:
        # Tampered / incomplete — still refuse.
        return False
    return bool(decision.get("approved")) and bool(decision.get("merge_allowed"))
