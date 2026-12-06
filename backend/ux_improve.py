"""Parallel UX self-improvement agent (Decisions-gated).

Loop (separate from adaptive tutor learning):
1. Aggregate UX metrics
2. Decisions: metric health
3. Decisions: root-cause attribution (UI surface and/or backend path)
4. Decisions: UI vs backend vs both + which patch lever
5. Decisions: structured proposal fields (assembled to Markdown — **no Chat**)
6. Hand off to ``ux_pr_gate`` for PR suggestion + Decisions approve/reject

**Hard preference:** every diagnosis / attribution / lever / proposal / PR gate
step uses ``POST /v1/decisions`` with ``gpt-6-luna`` only. Chat is not used in
this loop. Stable Decisions input prefixes cut redundant token spend.
"""

from __future__ import annotations

import json
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from backend import ux_metrics
from backend import ux_pr_gate
from backend.tutor import DECISIONS_MODEL, create_decision
from rag.observability.langfuse_tracing import traced_span

DecisionFn = Callable[..., dict[str, Any]]

# Stable Decisions prefix — identical across loop steps for prefix reuse.
UX_IMPROVE_PROTOCOL = """\
## ATLAS UX self-improvement protocol (stable prefix — do not vary per run)

You are the parallel UX improvement controller for the ATLAS adaptive RAG tutor.
This loop is SEPARATE from the learning tutor (diagnostic / chapters / mastery).

Goals:
1. Measure satisfaction proxies: session completion, chapter abandon, test retry,
   time-to-first-answer, demo engagement, explicit ratings when present.
2. Detect unhealthy drops vs baseline floors/ceilings.
3. Attribute which UI surface and/or backend path caused the drop.
4. Choose one lever: frontend (UI), backend (API/tutor path), or both.
5. Structure the proposal via Decisions choices (no free-form Chat in this loop).
6. Never silently merge — every PR needs a Decisions approve record.
7. Do not flip formal retrieve defaults or re-embed locked docs for UX tweaks.
8. Prefer minimal redundant API calls; reuse this identical protocol prefix.

Surfaces: boot, diagnostic, chapter, test, results, mind_map, demo_lab.
Backend paths: /tutor/diagnostic/start, /tutor/diagnostic/answer, /tutor/chapter,
/tutor/test, /tutor/advance, /tutor/mind-map, /tutor/session, /tutor/next-chapter.

When uncertain, prefer a small reversible frontend clarity fix over backend
scoring changes. Always return structured Decisions answers only.
"""


class UXImproveState(TypedDict, total=False):
    metrics: dict[str, Any]
    baseline: dict[str, Any]
    healthy: bool | None
    health_detail: dict[str, Any]
    attribution: dict[str, Any]
    lever: dict[str, Any]
    proposal: dict[str, Any]
    pr_gate: dict[str, Any]
    skip_pr: bool
    dry_run: bool
    error: str | None


def _answers_by_name(decision: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for ans in decision.get("answers") or []:
        if isinstance(ans, dict) and ans.get("name"):
            out[str(ans["name"])] = ans
    return out


def _predicate_true(ans: dict[str, Any] | None, *, threshold: float = 0.5) -> bool:
    if not ans:
        return False
    try:
        return float(ans.get("probability") or 0.0) >= threshold
    except (TypeError, ValueError):
        return False


def _choice_value(ans: dict[str, Any] | None) -> str | None:
    if not ans:
        return None
    val = ans.get("choice")
    return str(val) if val is not None else None


def _decisions_input(variable_body: str) -> list[dict[str, Any]]:
    """Stable protocol first, variable metrics last — prompt-prefix friendly."""
    return [
        {"role": "system", "content": UX_IMPROVE_PROTOCOL},
        {"role": "user", "content": variable_body},
    ]


def score_health(
    *,
    metrics: dict[str, Any],
    baseline: dict[str, Any] | None = None,
    decision_fn: DecisionFn | None = None,
) -> dict[str, Any]:
    """Decisions: are UX satisfaction proxies healthy vs baseline?"""
    base = baseline or ux_metrics.load_baseline()
    proxies = metrics.get("proxies") or {}
    body = (
        "Assess ATLAS UX metric health against baseline.\n\n"
        f"BASELINE:\n{json.dumps(base, indent=2)}\n\n"
        f"CURRENT PROXIES:\n{json.dumps(proxies, indent=2)}\n\n"
        f"EVENT COUNTS:\n{json.dumps(metrics.get('event_counts') or {}, indent=2)}\n"
    )
    decide = decision_fn or create_decision
    questions = [
        {
            "id": "healthy",
            "name": "healthy",
            "type": "predicate",
            "statement": (
                "Overall UX satisfaction proxies are healthy relative to the "
                "baseline floors/ceilings (completion high enough; abandon/retry "
                "and time-to-first-answer not too high; ratings OK when present)."
            ),
        },
        {
            "id": "severity_completion",
            "name": "severity_completion",
            "type": "predicate",
            "statement": "Session completion rate is a primary concern right now.",
        },
        {
            "id": "severity_abandon",
            "name": "concern_abandon",
            "type": "predicate",
            "statement": "Chapter abandon rate is a primary concern right now.",
        },
        {
            "id": "concern_retry",
            "name": "concern_retry",
            "type": "predicate",
            "statement": "Test retry rate is a primary concern right now.",
        },
        {
            "id": "concern_ttfa",
            "name": "concern_ttfa",
            "type": "predicate",
            "statement": "Time-to-first-answer latency is a primary concern right now.",
        },
    ]
    with traced_span(
        "ux.health",
        trace_name="ux-improve-health",
        tags=["ux", "decisions"],
        metadata={"model": DECISIONS_MODEL},
        input={"proxy_keys": list(proxies.keys())},
    ) as span:
        decision = decide(input=_decisions_input(body), questions=questions)
        by_name = _answers_by_name(decision)
        healthy = _predicate_true(by_name.get("healthy"))
        detail = {
            "healthy": healthy,
            "concerns": {
                "completion": _predicate_true(by_name.get("concern_completion")),
                "abandon": _predicate_true(by_name.get("concern_abandon")),
                "retry": _predicate_true(by_name.get("concern_retry")),
                "ttfa": _predicate_true(by_name.get("concern_ttfa")),
            },
            "raw_answers": by_name,
            "baseline": base,
            "model": DECISIONS_MODEL,
        }
        span.update(output={"healthy": healthy, "concerns": detail["concerns"]})
    return detail


def attribute_drop(
    *,
    metrics: dict[str, Any],
    health: dict[str, Any],
    decision_fn: DecisionFn | None = None,
) -> dict[str, Any]:
    """Decisions: which UI surface and/or backend path caused the drop?"""
    surfaces = list((metrics.get("by_surface") or {}).keys()) or list(
        ux_metrics.SURFACE_CATALOG.keys()
    )
    paths = list((metrics.get("by_backend_path") or {}).keys()) or [
        "/tutor/diagnostic/start",
        "/tutor/diagnostic/answer",
        "/tutor/chapter",
        "/tutor/test",
        "/tutor/advance",
        "/tutor/mind-map",
        "unknown",
    ]
    # Keep choice lists bounded for Decisions.
    surface_choices = [{"value": s, "description": f"UI surface: {s}"} for s in surfaces[:12]]
    if "unknown" not in {c["value"] for c in surface_choices}:
        surface_choices.append({"value": "unknown", "description": "Unclear surface"})
    path_choices = [{"value": p, "description": f"Backend path: {p}"} for p in paths[:12]]
    if "unknown" not in {c["value"] for c in path_choices}:
        path_choices.append({"value": "unknown", "description": "Unclear backend path"})

    body = (
        "Attribute the UX satisfaction drop to the most likely UI surface and "
        "backend path. Prefer surfaces/paths with worse proxy signals.\n\n"
        f"HEALTH:\n{json.dumps({k: health.get(k) for k in ('healthy', 'concerns')}, indent=2)}\n\n"
        f"BY SURFACE:\n{json.dumps(metrics.get('by_surface') or {}, indent=2)}\n\n"
        f"BY BACKEND PATH:\n{json.dumps(metrics.get('by_backend_path') or {}, indent=2)}\n\n"
        f"PROXIES:\n{json.dumps(metrics.get('proxies') or {}, indent=2)}\n"
    )
    decide = decision_fn or create_decision
    questions = [
        {
            "id": "ui_surface",
            "name": "ui_surface",
            "type": "choice",
            "question": "Which UI surface is the primary root cause?",
            "choices": surface_choices,
        },
        {
            "id": "backend_path",
            "name": "backend_path",
            "type": "choice",
            "question": "Which backend path is the primary root cause?",
            "choices": path_choices,
        },
        {
            "id": "confidence_high",
            "name": "confidence_high",
            "type": "predicate",
            "statement": "Attribution confidence is high enough to act this cycle.",
        },
    ]
    with traced_span(
        "ux.attribute",
        trace_name="ux-improve-attribute",
        tags=["ux", "decisions"],
        metadata={"model": DECISIONS_MODEL},
        input={"surfaces": surfaces[:12], "paths": paths[:12]},
    ) as span:
        decision = decide(input=_decisions_input(body), questions=questions)
        by_name = _answers_by_name(decision)
        result = {
            "ui_surface": _choice_value(by_name.get("ui_surface")) or "unknown",
            "backend_path": _choice_value(by_name.get("backend_path")) or "unknown",
            "confidence_high": _predicate_true(by_name.get("confidence_high")),
            "raw_answers": by_name,
            "model": DECISIONS_MODEL,
        }
        span.update(output=result)
    return result


def choose_lever(
    *,
    attribution: dict[str, Any],
    health: dict[str, Any],
    decision_fn: DecisionFn | None = None,
) -> dict[str, Any]:
    """Decisions: UI vs backend vs both, and which concrete patch to try."""
    body = (
        "Choose the change lever for this UX improve cycle.\n\n"
        f"ATTRIBUTION:\n{json.dumps(attribution, indent=2, default=str)}\n\n"
        f"HEALTH CONCERNS:\n{json.dumps(health.get('concerns') or {}, indent=2)}\n"
    )
    decide = decision_fn or create_decision
    questions = [
        {
            "id": "target",
            "name": "target",
            "type": "choice",
            "question": "Should this cycle change UI, backend, or both?",
            "choices": [
                {"value": "ui", "description": "Frontend / UX copy / flow only"},
                {"value": "backend", "description": "API / tutor path / latency only"},
                {"value": "both", "description": "Coordinated frontend + backend change"},
            ],
        },
        {
            "id": "patch",
            "name": "patch",
            "type": "choice",
            "question": "Which concrete patch lever should we try first?",
            "choices": [
                {
                    "value": "clarify_cta",
                    "description": "Clarify CTAs / next-step copy on the attributed surface",
                },
                {
                    "value": "reduce_friction",
                    "description": "Reduce steps / form friction before first answer",
                },
                {
                    "value": "speed_path",
                    "description": "Cut backend latency / redundant calls on attributed path",
                },
                {
                    "value": "demo_affordance",
                    "description": "Improve demo lab discoverability / engagement",
                },
                {
                    "value": "test_feedback",
                    "description": "Improve test results feedback without breaking N+2 coaching",
                },
                {
                    "value": "abandon_recovery",
                    "description": "Add resume / recovery affordances for chapter abandon",
                },
            ],
        },
        {
            "id": "act_now",
            "name": "act_now",
            "type": "predicate",
            "statement": "We should open a PR suggestion this cycle (not wait for more data).",
        },
    ]
    with traced_span(
        "ux.lever",
        trace_name="ux-improve-lever",
        tags=["ux", "decisions"],
        metadata={"model": DECISIONS_MODEL},
        input={"surface": attribution.get("ui_surface")},
    ) as span:
        decision = decide(input=_decisions_input(body), questions=questions)
        by_name = _answers_by_name(decision)
        result = {
            "target": _choice_value(by_name.get("target")) or "ui",
            "patch": _choice_value(by_name.get("patch")) or "clarify_cta",
            "act_now": _predicate_true(by_name.get("act_now")),
            "raw_answers": by_name,
            "model": DECISIONS_MODEL,
        }
        span.update(output=result)
    return result


_PATCH_BLURBS = {
    "clarify_cta": "Clarify CTAs / next-step copy on the attributed surface.",
    "reduce_friction": "Reduce steps / form friction before first answer.",
    "speed_path": "Cut backend latency / redundant calls on the attributed path.",
    "demo_affordance": "Improve demo lab discoverability / engagement.",
    "test_feedback": "Improve test results feedback without breaking N+2 coaching.",
    "abandon_recovery": "Add resume / recovery affordances for chapter abandon.",
}


def draft_proposal(
    *,
    metrics: dict[str, Any],
    health: dict[str, Any],
    attribution: dict[str, Any],
    lever: dict[str, Any],
    decision_fn: DecisionFn | None = None,
) -> dict[str, Any]:
    """Decisions-structured proposal (gpt-6-luna only — no Chat)."""
    target = str(lever.get("target") or "ui")
    surface = str(attribution.get("ui_surface") or "unknown")
    patch = str(lever.get("patch") or "clarify_cta")
    files = _files_hint(target, surface)
    file_choices = (
        [{"value": f, "description": f"Primary edit: {f}"} for f in files]
        or [{"value": "frontend/app.js", "description": "Default frontend entry"}]
    )
    body = (
        "Structure the UX improvement proposal via Decisions choices only "
        "(no free-form prose generation).\n\n"
        f"healthy={health.get('healthy')}\n"
        f"concerns={json.dumps(health.get('concerns') or {})}\n"
        f"attribution={json.dumps({k: attribution.get(k) for k in ('ui_surface', 'backend_path', 'confidence_high')})}\n"
        f"lever={json.dumps({k: lever.get(k) for k in ('target', 'patch', 'act_now')})}\n"
        f"proxies={json.dumps(metrics.get('proxies') or {})}\n"
        f"candidate_files={json.dumps(files)}\n"
    )
    decide = decision_fn or create_decision
    questions = [
        {
            "id": "primary_file",
            "name": "primary_file",
            "type": "choice",
            "question": "Which file should be the primary edit for this patch?",
            "choices": file_choices,
        },
        {
            "id": "acceptance",
            "name": "acceptance",
            "type": "choice",
            "question": "Which acceptance check should gate success?",
            "choices": [
                {
                    "value": "completion_up",
                    "description": "Session completion rate rises vs prior snapshot",
                },
                {
                    "value": "abandon_down",
                    "description": "Chapter abandon per session falls vs prior snapshot",
                },
                {
                    "value": "retry_down",
                    "description": "Test retry per session falls vs prior snapshot",
                },
                {
                    "value": "ttfa_down",
                    "description": "Average time-to-first-answer falls vs prior snapshot",
                },
                {
                    "value": "demo_up",
                    "description": "Demo engagement count rises vs prior snapshot",
                },
                {
                    "value": "rating_up",
                    "description": "Explicit rating average rises when ratings exist",
                },
            ],
        },
        {
            "id": "urgency",
            "name": "urgency",
            "type": "choice",
            "question": "How urgent is shipping this patch?",
            "choices": [
                {"value": "low", "description": "Nice-to-have; can wait for more data"},
                {"value": "medium", "description": "Ship this cycle after CI + spot check"},
                {"value": "high", "description": "Priority UX drop — ship ASAP after gate"},
            ],
        },
        {
            "id": "copy_change",
            "name": "copy_change",
            "type": "predicate",
            "statement": "This patch should include user-visible copy / CTA wording changes.",
        },
        {
            "id": "layout_change",
            "name": "layout_change",
            "type": "predicate",
            "statement": "This patch should include layout / interaction structure changes.",
        },
        {
            "id": "api_change",
            "name": "api_change",
            "type": "predicate",
            "statement": "This patch should include backend API or tutor-path changes.",
        },
    ]
    with traced_span(
        "ux.proposal",
        trace_name="ux-improve-proposal",
        tags=["ux", "decisions"],
        metadata={"model": DECISIONS_MODEL},
        input={"patch": patch, "target": target},
    ) as span:
        decision = decide(input=_decisions_input(body), questions=questions)
        by_name = _answers_by_name(decision)
        primary_file = _choice_value(by_name.get("primary_file")) or files[0]
        acceptance = _choice_value(by_name.get("acceptance")) or "completion_up"
        urgency = _choice_value(by_name.get("urgency")) or "medium"
        copy_change = _predicate_true(by_name.get("copy_change"))
        layout_change = _predicate_true(by_name.get("layout_change"))
        api_change = _predicate_true(by_name.get("api_change"))
        # Deterministic Markdown from Decisions fields — still no Chat.
        summary_md = _assemble_proposal_md(
            patch=patch,
            target=target,
            surface=surface,
            backend_path=str(attribution.get("backend_path") or "unknown"),
            primary_file=primary_file,
            files=files,
            acceptance=acceptance,
            urgency=urgency,
            copy_change=copy_change,
            layout_change=layout_change,
            api_change=api_change,
            concerns=health.get("concerns") or {},
            proxies=metrics.get("proxies") or {},
        )
        proposal = {
            "title": f"ux: {patch} on {surface}",
            "target": target,
            "patch": patch,
            "ui_surface": surface,
            "backend_path": attribution.get("backend_path"),
            "primary_file": primary_file,
            "acceptance": acceptance,
            "urgency": urgency,
            "copy_change": copy_change,
            "layout_change": layout_change,
            "api_change": api_change,
            "summary_md": summary_md,
            "files_hint": files,
            "model": DECISIONS_MODEL,
            "raw_answers": by_name,
        }
        span.update(
            output={
                "title": proposal["title"],
                "primary_file": primary_file,
                "acceptance": acceptance,
            }
        )
    return proposal


def _assemble_proposal_md(
    *,
    patch: str,
    target: str,
    surface: str,
    backend_path: str,
    primary_file: str,
    files: list[str],
    acceptance: str,
    urgency: str,
    copy_change: bool,
    layout_change: bool,
    api_change: bool,
    concerns: dict[str, Any],
    proxies: dict[str, Any],
) -> str:
    blurb = _PATCH_BLURBS.get(patch, patch)
    scopes = []
    if copy_change:
        scopes.append("copy/CTA")
    if layout_change:
        scopes.append("layout/interaction")
    if api_change:
        scopes.append("backend API/path")
    scope_line = ", ".join(scopes) if scopes else "scoped minimal tweak"
    return "\n".join(
        [
            "## Problem",
            f"- Patch lever: `{patch}` — {blurb}",
            f"- Target: `{target}`; surface `{surface}`; path `{backend_path}`",
            f"- Concerns: `{json.dumps(concerns)}`",
            f"- Proxies: `{json.dumps(proxies)}`",
            "",
            "## Change",
            f"- Primary file: `{primary_file}`",
            f"- Files hint: {', '.join(f'`{f}`' for f in files) or '_n/a_'}",
            f"- Scope flags: {scope_line}",
            f"- Urgency: `{urgency}`",
            "",
            "## Acceptance",
            f"- Gate metric: `{acceptance}` vs prior UX snapshot",
            "- Do not flip formal retrieve defaults or re-embed locked docs",
            "- Merge only with Decisions approve record (no silent merges)",
        ]
    )


def _files_hint(target: str | None, surface: str | None) -> list[str]:
    files: list[str] = []
    t = (target or "ui").lower()
    if t in {"ui", "both"}:
        files.extend(["frontend/app.js", "frontend/index.html", "frontend/styles.css"])
        if surface == "demo_lab":
            files.append("frontend/demos.js")
    if t in {"backend", "both"}:
        files.extend(["backend/tutor.py", "backend/app.py"])
        if surface == "demo_lab":
            files.append("backend/demo_lab.py")
    return files


def _heuristic_decision_fn(metrics: dict[str, Any], baseline: dict[str, Any]) -> DecisionFn:
    """Offline Decisions stand-in for dry-run / tests without OpenAI."""
    proxies = metrics.get("proxies") or {}

    def _num(key: str) -> float | None:
        v = proxies.get(key)
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    completion = _num("session_completion_rate")
    abandon = _num("chapter_abandon_per_session")
    retry = _num("test_retry_per_session")
    ttfa = _num("time_to_first_answer_ms_avg")
    rating = _num("explicit_rating_avg")

    unhealthy_bits = []
    if completion is not None and completion < float(baseline.get("session_completion_rate_min", 0.55)):
        unhealthy_bits.append("completion")
    if abandon is not None and abandon > float(baseline.get("chapter_abandon_per_session_max", 0.35)):
        unhealthy_bits.append("abandon")
    if retry is not None and retry > float(baseline.get("test_retry_per_session_max", 0.5)):
        unhealthy_bits.append("retry")
    if ttfa is not None and ttfa > float(baseline.get("time_to_first_answer_ms_max", 12000)):
        unhealthy_bits.append("ttfa")
    if rating is not None and rating < float(baseline.get("explicit_rating_min", 3.5)):
        unhealthy_bits.append("rating")

    healthy = not unhealthy_bits
    # Prefer chapter surface when abandon fires; else test; else boot.
    surface = "chapter" if "abandon" in unhealthy_bits else (
        "test" if "retry" in unhealthy_bits else (
            "diagnostic" if "ttfa" in unhealthy_bits else "boot"
        )
    )
    path_map = {
        "chapter": "/tutor/chapter",
        "test": "/tutor/test",
        "diagnostic": "/tutor/diagnostic/answer",
        "boot": "/tutor/diagnostic/start",
    }
    path = path_map.get(surface, "unknown")
    patch = (
        "abandon_recovery"
        if "abandon" in unhealthy_bits
        else (
            "test_feedback"
            if "retry" in unhealthy_bits
            else ("speed_path" if "ttfa" in unhealthy_bits else "clarify_cta")
        )
    )

    def _decide(*, input: Any, questions: list[dict[str, Any]]) -> dict[str, Any]:
        answers: list[dict[str, Any]] = []
        for q in questions:
            name = str(q.get("name") or "")
            qtype = q.get("type")
            if qtype == "predicate":
                if name == "healthy":
                    p = 0.85 if healthy else 0.15
                elif name.startswith("concern_"):
                    key = name.replace("concern_", "")
                    p = 0.8 if key in unhealthy_bits or (key == "completion" and "completion" in unhealthy_bits) else 0.2
                elif name == "confidence_high":
                    p = 0.75 if unhealthy_bits else 0.4
                elif name == "act_now":
                    p = 0.8 if unhealthy_bits else 0.2
                elif name == "approve":
                    p = 0.7 if unhealthy_bits else 0.3
                elif name == "scope_ok":
                    p = 0.9
                elif name == "copy_change":
                    p = 0.8 if patch in {"clarify_cta", "abandon_recovery", "demo_affordance"} else 0.3
                elif name == "layout_change":
                    p = 0.75 if patch in {"reduce_friction", "abandon_recovery", "demo_affordance"} else 0.25
                elif name == "api_change":
                    p = 0.8 if patch == "speed_path" else 0.2
                else:
                    p = 0.5
                answers.append({"type": "predicate", "name": name, "probability": p})
            elif qtype == "choice":
                choices = q.get("choices") or []
                values = [c.get("value") for c in choices]
                if name == "ui_surface":
                    value = surface if surface in values else (values[0] if values else "unknown")
                elif name == "backend_path":
                    value = path if path in values else (values[0] if values else "unknown")
                elif name == "target":
                    value = "ui" if "ui" in values else (values[0] if values else "ui")
                elif name == "patch":
                    value = patch if patch in values else (values[0] if values else "clarify_cta")
                elif name == "risk":
                    value = "low" if "low" in values else (values[0] if values else "medium")
                elif name == "primary_file":
                    prefer = "frontend/app.js"
                    if patch == "speed_path":
                        prefer = "backend/tutor.py"
                    value = prefer if prefer in values else (values[0] if values else prefer)
                elif name == "acceptance":
                    accept_map = {
                        "abandon": "abandon_down",
                        "retry": "retry_down",
                        "ttfa": "ttfa_down",
                        "completion": "completion_up",
                        "rating": "rating_up",
                    }
                    prefer = "completion_up"
                    for bit in unhealthy_bits:
                        if bit in accept_map:
                            prefer = accept_map[bit]
                            break
                    value = prefer if prefer in values else (values[0] if values else prefer)
                elif name == "urgency":
                    value = "high" if unhealthy_bits else "low"
                    if value not in values:
                        value = values[0] if values else "medium"
                else:
                    value = values[0] if values else "unknown"
                answers.append(
                    {"type": "choice", "name": name, "choice": value, "confidence": 0.6}
                )
            else:
                answers.append({"type": "refusal", "name": name})
        return {"model": DECISIONS_MODEL, "answers": answers}

    return _decide


def run_improve_cycle(
    *,
    decision_fn: DecisionFn | None = None,
    dry_run: bool = False,
    force: bool = False,
    skip_pr: bool = False,
    use_graph: bool = True,
    seed_if_empty: bool = False,
) -> dict[str, Any]:
    """Run one UX improve cycle. Returns full decision trail (no silent merge)."""
    if seed_if_empty and not ux_metrics.load_events(limit=1):
        ux_metrics.seed_demo_events()

    metrics = ux_metrics.aggregate_metrics()
    ux_metrics.save_snapshot(metrics)
    baseline = ux_metrics.load_baseline()

    if dry_run and decision_fn is None:
        decision_fn = _heuristic_decision_fn(metrics, baseline)

    if use_graph and decision_fn is None and not dry_run:
        # Live path can use LangGraph; injectables prefer linear for tests.
        state = _run_langgraph(
            metrics=metrics,
            baseline=baseline,
            dry_run=dry_run,
            skip_pr=skip_pr,
            force=force,
        )
        return state

    health = score_health(metrics=metrics, baseline=baseline, decision_fn=decision_fn)
    result: dict[str, Any] = {
        "metrics": metrics,
        "baseline": baseline,
        "healthy": health.get("healthy"),
        "health_detail": health,
        "model": DECISIONS_MODEL,
        "dry_run": dry_run,
    }

    if health.get("healthy") and not force:
        result["status"] = "healthy_noop"
        result["message"] = "Metrics healthy — no PR this cycle."
        return result

    attribution = attribute_drop(
        metrics=metrics, health=health, decision_fn=decision_fn
    )
    lever = choose_lever(attribution=attribution, health=health, decision_fn=decision_fn)
    result["attribution"] = attribution
    result["lever"] = lever

    if not lever.get("act_now") and not force:
        result["status"] = "wait_more_data"
        result["message"] = "Decisions deferred action — gather more metrics."
        return result

    proposal = draft_proposal(
        metrics=metrics,
        health=health,
        attribution=attribution,
        lever=lever,
        decision_fn=decision_fn,
    )
    result["proposal"] = proposal

    if skip_pr:
        result["status"] = "proposal_only"
        return result

    gate = ux_pr_gate.suggest_and_gate(
        proposal=proposal,
        health=health,
        attribution=attribution,
        lever=lever,
        metrics_summary=metrics.get("proxies") or {},
        decision_fn=decision_fn,
        dry_run=dry_run,
    )
    result["pr_gate"] = gate
    result["status"] = "approved" if gate.get("approved") else "rejected"
    return result


def _run_langgraph(
    *,
    metrics: dict[str, Any],
    baseline: dict[str, Any],
    dry_run: bool,
    skip_pr: bool,
    force: bool,
) -> dict[str, Any]:
    """Optional LangGraph wiring of the same linear nodes."""

    def node_health(state: UXImproveState) -> UXImproveState:
        health = score_health(metrics=state["metrics"], baseline=state["baseline"])
        return {
            "healthy": bool(health.get("healthy")),
            "health_detail": health,
        }

    def node_attr(state: UXImproveState) -> UXImproveState:
        if state.get("healthy") and not force:
            return {"error": None}
        attr = attribute_drop(metrics=state["metrics"], health=state["health_detail"])
        lever = choose_lever(attribution=attr, health=state["health_detail"])
        return {"attribution": attr, "lever": lever}

    def node_proposal(state: UXImproveState) -> UXImproveState:
        if state.get("healthy") and not force:
            return {}
        lever = state.get("lever") or {}
        if not lever.get("act_now") and not force:
            return {}
        prop = draft_proposal(
            metrics=state["metrics"],
            health=state["health_detail"],
            attribution=state.get("attribution") or {},
            lever=lever,
        )
        return {"proposal": prop}

    def node_gate(state: UXImproveState) -> UXImproveState:
        if skip_pr or not state.get("proposal"):
            return {"skip_pr": True}
        if state.get("healthy") and not force:
            return {}
        gate = ux_pr_gate.suggest_and_gate(
            proposal=state["proposal"],
            health=state["health_detail"],
            attribution=state.get("attribution") or {},
            lever=state.get("lever") or {},
            metrics_summary=(state.get("metrics") or {}).get("proxies") or {},
            dry_run=dry_run,
        )
        return {"pr_gate": gate}

    g: StateGraph = StateGraph(UXImproveState)
    g.add_node("health", node_health)
    g.add_node("attribute", node_attr)
    g.add_node("proposal", node_proposal)
    g.add_node("gate", node_gate)
    g.add_edge(START, "health")
    g.add_edge("health", "attribute")
    g.add_edge("attribute", "proposal")
    g.add_edge("proposal", "gate")
    g.add_edge("gate", END)
    app = g.compile()
    out = app.invoke(
        {
            "metrics": metrics,
            "baseline": baseline,
            "dry_run": dry_run,
            "skip_pr": skip_pr,
        }
    )
    # Normalize status like linear path.
    if out.get("healthy") and not force:
        out["status"] = "healthy_noop"
        out["message"] = "Metrics healthy — no PR this cycle."
    elif out.get("pr_gate"):
        out["status"] = "approved" if out["pr_gate"].get("approved") else "rejected"
    elif out.get("proposal"):
        out["status"] = "proposal_only"
    elif out.get("lever") and not (out.get("lever") or {}).get("act_now"):
        out["status"] = "wait_more_data"
    else:
        out["status"] = "incomplete"
    out["model"] = DECISIONS_MODEL
    return dict(out)
