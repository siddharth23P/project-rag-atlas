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
    "Approve ONLY when a justified learning-blocker root cause is named with "
    "evidence (why the learner cannot learn / keeps repeating failures). "
    "Reject symptom-only, click-preference, or shallow button/CTA cosmetics. "
    "Never flip formal retrieve defaults or re-embed locked docs. "
    "No silent merges — decision record required."
)

DecisionFn = Callable[..., dict[str, Any]]

# Merge automation MUST check this — silent merges are forbidden.
GATE_REQUIRED = True

# Dry-run / keyless weekly cron must never mint a live gpt-6-luna gate record.
DRY_RUN_MODEL = "heuristic-dry-run"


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
            "### Attribution (learning-blocker root cause required)",
            f"- Symptom: `{(attribution or {}).get('symptom') or proposal.get('symptom')}`",
            f"- Root cause: `{(attribution or {}).get('root_cause') or proposal.get('root_cause')}`",
            f"- Evidence chain: `{(attribution or {}).get('evidence_chain') or proposal.get('evidence_chain')}`",
            f"- UI surface: `{surface}`",
            f"- Backend path: `{(attribution or {}).get('backend_path') or proposal.get('backend_path')}`",
            f"- Lever: target=`{(lever or {}).get('target') or proposal.get('target')}`, "
            f"patch=`{(lever or {}).get('patch') or patch}`",
            "",
            "Root cause ≠ UI preference friction. Patches must fix blocked understanding / repeated failures.",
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
        "Reject if learning-blocker root cause is missing/unjustified, the fix is "
        "symptom-only or click-preference cosmetics, out of scope (retrieve defaults "
        "/ re-embed), or risk outweighs benefit.\n\n"
        f"SUGGESTION:\n{json.dumps({k: suggestion.get(k) for k in ('branch_name', 'title', 'files_hint')}, indent=2)}\n\n"
        f"PROPOSAL:\n{json.dumps({k: proposal.get(k) for k in ('target', 'patch', 'ui_surface', 'backend_path', 'symptom', 'root_cause', 'evidence_chain', 'not_shallow_button_fix', 'summary_md')}, indent=2)}\n\n"
        f"HEALTH:\n{json.dumps((health or {}).get('concerns') or {}, indent=2)}\n\n"
        f"ATTRIBUTION:\n{json.dumps({k: (attribution or {}).get(k) for k in ('symptom', 'root_cause', 'evidence_chain', 'blocks_learning', 'ready', 'is_shallow_fix', 'is_click_preference')}, indent=2, default=str)}\n\n"
        f"LEVER:\n{json.dumps(lever or {}, indent=2, default=str)}\n"
    )
    decide = decision_fn or create_decision
    questions = [
        {
            "id": "approve",
            "name": "approve",
            "type": "predicate",
            "statement": (
                "Approve opening this UX improvement PR after human/CI review. "
                "False means reject — do not merge."
            ),
        },
        {
            "id": "root_cause_named",
            "name": "root_cause_named",
            "type": "predicate",
            "statement": (
                "A justified learning-blocker root cause is named with evidence "
                "(why the learner cannot learn / keeps failing) — not click preference."
            ),
        },
        {
            "id": "scope_ok",
            "name": "scope_ok",
            "type": "predicate",
            "statement": (
                "The change stays in product/pedagogy UX-tutor scope and does not flip "
                "formal retrieve defaults or re-embed locked docs."
            ),
        },
        {
            "id": "risk",
            "name": "risk",
            "type": "choice",
            "question": "What is the residual risk if this ships?",
            "choices": [
                {"value": "low", "description": "Reversible pedagogy/product tweak"},
                {"value": "medium", "description": "Noticeable learning-path change; needs CI + spot check"},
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
        root_ans = by_name.get("root_cause_named") or {}
        try:
            root_p = float(root_ans.get("probability") or 0.0)
        except (TypeError, ValueError):
            root_p = 0.0
        # Code-side: refuse if attribution is not learning-blocker ready.
        attr_ready = bool((attribution or {}).get("ready"))
        if (attribution or {}).get("is_click_preference") or (attribution or {}).get(
            "is_shallow_fix"
        ):
            attr_ready = False
        if str((attribution or {}).get("root_cause") or "") in {
            "",
            "unknown_needs_more_data",
            "click_preference_not_root",
        }:
            attr_ready = False
        risk_ans = by_name.get("risk") or {}
        risk = str(risk_ans.get("choice") or "medium")
        approved = (
            approve_p >= 0.5
            and scope_p >= 0.5
            and root_p >= 0.5
            and attr_ready
            and risk != "high"
        )
        record = {
            "decision_id": str(uuid.uuid4()),
            "created_at": _utc_now(),
            "model": DECISIONS_MODEL,
            "suggestion_id": suggestion.get("suggestion_id"),
            "branch_name": suggestion.get("branch_name"),
            "approved": approved,
            "approve_probability": approve_p,
            "scope_ok_probability": scope_p,
            "root_cause_named_probability": root_p,
            "attribution_ready": attr_ready,
            "risk": risk,
            "raw_answers": by_name,
            "gate_required": GATE_REQUIRED,
            "merge_allowed": bool(approved),  # still needs human/CI — never silent
            "silent_merge_forbidden": True,
        }
        span.update(output={"approved": approved, "risk": risk, "attr_ready": attr_ready})
    return record


def _dry_run_gate_record(
    suggestion: dict[str, Any],
    *,
    simulated: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a clearly labeled heuristic gate record that can never authorize merge.

    Keyless weekly cron (``--dry-run --seed``) injects a heuristic ``decision_fn``,
    so the old ``dry_run and decision_fn is None`` stub never ran. Always mint a
    non-live record: ``merge_allowed=false``, model ≠ ``gpt-6-luna``.
    """
    sim = simulated or {}
    return {
        "decision_id": str(sim.get("decision_id") or uuid.uuid4()),
        "created_at": _utc_now(),
        "model": DRY_RUN_MODEL,
        "live_decisions": False,
        "dry_run": True,
        "heuristic": True,
        "suggestion_id": suggestion["suggestion_id"],
        "branch_name": suggestion["branch_name"],
        # Never authorize merge from a dry-run / heuristic path.
        "approved": False,
        "merge_allowed": False,
        "approve_probability": float(sim.get("approve_probability") or 0.0),
        "scope_ok_probability": float(sim.get("scope_ok_probability") or 0.0),
        "root_cause_named_probability": float(
            sim.get("root_cause_named_probability") or 0.0
        ),
        "attribution_ready": bool(sim.get("attribution_ready")),
        "risk": str(sim.get("risk") or "medium"),
        "raw_answers": dict(sim.get("raw_answers") or {}),
        "gate_required": GATE_REQUIRED,
        "silent_merge_forbidden": True,
        "simulated_would_approve": bool(sim.get("approved")),
        "simulated_merge_allowed": bool(sim.get("merge_allowed")),
        "simulated_model": str(sim.get("model") or ""),
        "note": (
            "Dry-run / heuristic stand-in — not a live gpt-6-luna Decisions "
            "approval. Merge automation must refuse this record."
        ),
    }


def persist_decision_record(record: dict[str, Any], suggestion: dict[str, Any]) -> Any:
    """Write decision + suggestion JSON under data/ux_metrics/decisions/."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    sid = str(record.get("decision_id") or uuid.uuid4())[:8]
    path = ux_metrics.decisions_dir() / f"pr_gate_{stamp}_{sid}.json"
    dry = bool(record.get("dry_run") or record.get("heuristic"))
    note = (
        "Dry-run/heuristic gate record — merge_allowed must stay false; "
        "assert_merge_allowed refuses these. Not a live gpt-6-luna approval."
        if dry
        else (
            "Merge automation must require decision.approved==true, "
            "live gpt-6-luna model, and dry_run/heuristic unset; no silent merges."
        )
    )
    payload = {
        "decision": record,
        "suggestion": suggestion,
        "note": note,
        "dry_run": dry,
        "live_decisions": (not dry) and bool(record.get("live_decisions", True)),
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
    if dry_run:
        # Heuristic may still run for observability, but the persisted gate
        # record must never look like a live gpt-6-luna approval.
        simulated = None
        if decision_fn is not None:
            simulated = decide_pr_approval(
                suggestion=suggestion,
                proposal=proposal,
                health=health,
                attribution=attribution,
                lever=lever,
                decision_fn=decision_fn,
            )
        record = _dry_run_gate_record(suggestion, simulated=simulated)
    else:
        record = decide_pr_approval(
            suggestion=suggestion,
            proposal=proposal,
            health=health,
            attribution=attribution,
            lever=lever,
            decision_fn=decision_fn,
        )
        record = {
            **record,
            "dry_run": False,
            "heuristic": False,
            "live_decisions": True,
        }
    path = persist_decision_record(record, suggestion)
    return {
        "suggestion": suggestion,
        "decision": record,
        "decision_record_path": str(path),
        "approved": bool(record.get("approved")),
        "merge_allowed": bool(record.get("merge_allowed")),
        "dry_run": bool(record.get("dry_run")),
        "heuristic": bool(record.get("heuristic")),
        "silent_merge_forbidden": True,
        "how_to_proceed": (
            "Dry-run / heuristic only — record is not a live gpt-6-luna approval; "
            "merge automation must refuse. Re-run without --dry-run for a real gate."
            if dry_run
            else (
                "If approved: create branch from suggestion.branch_name, implement "
                "proposal.files_hint, open PR stacked on #113, attach decision record. "
                "Human/CI merge only — never auto-merge without this record."
                if record.get("approved")
                else "Rejected by Decisions — do not merge; revise proposal or gather metrics."
            )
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
    """Return True only when an explicit live Decisions approve record exists.

    Callers that automate merges MUST call this; returning False means abort.
    Dry-run / heuristic records (keyless weekly cron) are always refused.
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
    # Keyless weekly / --dry-run path must never authorize merge.
    if payload.get("dry_run") or decision.get("dry_run") or decision.get("heuristic"):
        return False
    if decision.get("live_decisions") is False or payload.get("live_decisions") is False:
        return False
    model = str(decision.get("model") or "")
    if model != DECISIONS_MODEL:
        # Refuse heuristic-dry-run labels and any non-live model stamp.
        return False
    return bool(decision.get("approved")) and bool(decision.get("merge_allowed"))
