"""Parallel UX self-improvement agent (Decisions-gated).

Loop (separate from adaptive tutor learning):
1. Aggregate UX metrics
2. Decisions: metric health
3. Decisions: **root-cause** attribution (past first-order symptoms) with evidence
4. Decisions: UI vs backend vs both + which patch lever (only if root cause ready)
5. Decisions: structured proposal fields (assembled to Markdown — **no Chat**)
6. Hand off to ``ux_pr_gate`` for PR suggestion + Decisions approve/reject

**Hard preference:** every diagnosis / attribution / lever / proposal / PR gate
step uses ``POST /v1/decisions`` with ``gpt-6-luna`` only. Chat is not used in
this loop. Stable Decisions input prefixes cut redundant token spend.

Root-cause-first (app/UX side): never ship a shallow "fix the button" patch
when only a surface symptom (e.g. chapter abandon) is named. Tutor coaching
root-cause diagnosis is owned separately by the tutor loop.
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

# First-order symptoms vs underlying learning blockers (product + pedagogy).
SYMPTOM_CHOICES = [
    {"value": "chapter_abandon", "description": "Symptom: chapter abandon rate high"},
    {"value": "low_completion", "description": "Symptom: session completion low"},
    {"value": "high_retry", "description": "Symptom: test retry / repeated failure high"},
    {"value": "repeating_same_misses", "description": "Symptom: learner keeps failing the same concepts"},
    {"value": "slow_ttfa", "description": "Symptom: time-to-first-answer slow (may block practice)"},
    {"value": "low_demo_engage", "description": "Symptom: interactive demos unused when stuck"},
    {"value": "low_rating", "description": "Symptom: explicit ratings low"},
    {"value": "unknown_symptom", "description": "Symptom unclear from proxies"},
]

# Root cause = why the learner cannot learn / keeps repeating failures.
# NOT UI preference friction ("doesn't like clicking") or cosmetic click reduction.
ROOT_CAUSE_CHOICES = [
    {
        "value": "unaddressed_concept_gap",
        "description": (
            "Learning block: diagnostic/graph gaps never become teachable chapter "
            "focus — learner keeps failing the same hole"
        ),
    },
    {
        "value": "weak_explanatory_content",
        "description": (
            "Learning block: chapter/demo explanations do not build mechanism "
            "understanding — retries without new insight"
        ),
    },
    {
        "value": "wrong_paper_pair",
        "description": (
            "Learning block: boot doc/subject pairing mismatches the learner's "
            "gap — practice cannot transfer"
        ),
    },
    {
        "value": "feedback_gap_blocks_learning",
        "description": (
            "Learning block: miss signals without usable learning feedback "
            "(N+2 deferral / scoring UX) so failures repeat"
        ),
    },
    {
        "value": "graph_misrepresents_mastery",
        "description": (
            "Learning block: mind-graph ratings/edges mislead study priority — "
            "learner practices the wrong prerequisites"
        ),
    },
    {
        "value": "demo_fails_to_teach",
        "description": (
            "Learning block: demo lab does not convey the algorithm intuition "
            "needed to stop repeating misses (not 'hard to click')"
        ),
    },
    {
        "value": "retrieve_grounds_poorly",
        "description": (
            "Learning block: retrieve/chapter grounding misses the concepts the "
            "learner is failing — content cannot teach the gap"
        ),
    },
    {
        "value": "practice_loop_broken",
        "description": (
            "Learning block: API errors or severe latency prevent attempting "
            "practice/answers — learning loop cannot run (not click preference)"
        ),
    },
    {
        "value": "content_before_mastery",
        "description": (
            "Learning block: content density advances past unmastered prerequisites "
            "— repeated failure from overload, not from button friction"
        ),
    },
    {
        "value": "click_preference_not_root",
        "description": (
            "INVALID as root: mere UI preference / click count annoyance. "
            "Choose unknown_needs_more_data or a real learning blocker instead."
        ),
    },
    {
        "value": "unknown_needs_more_data",
        "description": "Cannot name a justified learning-blocker root cause yet",
    },
]

EVIDENCE_CHAIN_CHOICES = [
    {
        "value": "same_topic_miss_cluster",
        "description": "Retries/abandons cluster on the same topics → unaddressed gap",
    },
    {
        "value": "retry_without_insight_gain",
        "description": "High retry with flat understanding → weak explanations / feedback gap",
    },
    {
        "value": "gap_nodes_then_fail",
        "description": "Mind-map gap nodes precede repeated misses → graph or teaching miss",
    },
    {
        "value": "demo_unused_while_failing",
        "description": "Stuck on concept while demo_engage stays low → demo fails to teach",
    },
    {
        "value": "boot_mismatch_early_fail",
        "description": "Early diagnostic fails after doc/subject boot → wrong_paper_pair",
    },
    {
        "value": "latency_prevents_attempts",
        "description": "Elevated TTFA/api_latency with fewer answers attempted → practice loop broken",
    },
    {
        "value": "advance_despite_gaps",
        "description": "Chapter advances while gaps/retries remain → content_before_mastery",
    },
    {
        "value": "insufficient_evidence",
        "description": "Evidence chain too thin — do not propose a patch yet",
    },
]

# Stable Decisions prefix — identical across loop steps for prefix reuse.
UX_IMPROVE_PROTOCOL = """\
## ATLAS UX self-improvement protocol (stable prefix — do not vary per run)

You are the parallel UX improvement controller for the ATLAS adaptive RAG tutor.
This loop is SEPARATE from the learning tutor (diagnostic / chapters / mastery).
Root-cause-first also applies to tutor coaching, but THAT diagnosis lives in the
tutor loop — here you diagnose **product + pedagogy** blockers that stop learning.

Goals:
1. Measure satisfaction proxies: session completion, chapter abandon, test retry,
   time-to-first-answer, demo engagement, explicit ratings when present.
2. Detect unhealthy drops vs baseline floors/ceilings.
3. **Root cause ≠ UI preference friction.** Do NOT treat "doesn't like clicking"
   or cosmetic click reduction as root causes. Ask: why can't the learner learn /
   why do they keep repeating the same failures?
4. Dig past first-order symptoms (abandon, retry, low rating) into learning
   blockers: unaddressed concept gaps, weak explanatory content, wrong paper
   pair, feedback gaps that block insight, graph misrepresenting mastery, demos
   that fail to teach, poor retrieve grounding, broken practice loops, content
   before mastery.
5. Require evidence chain: symptom → learning mechanism → named root cause
   before any patch. Reject shallow "fix the button / rename CTA / fewer clicks"
   proposals unless a justified learning-blocker root cause is named.
6. Prefer core product+pedagogy fixes that restore understanding over cosmetic UX.
7. Structure proposals via Decisions choices only (no Chat in this loop).
8. Never silently merge — every PR needs a Decisions approve record.
9. Do not flip formal retrieve defaults or re-embed locked docs for UX tweaks.
10. Prefer minimal redundant API calls; reuse this identical protocol prefix.

Surfaces: boot, diagnostic, chapter, test, results, mind_map, demo_lab.
Backend paths: /tutor/diagnostic/start, /tutor/diagnostic/answer, /tutor/chapter,
/tutor/test, /tutor/advance, /tutor/mind-map, /tutor/session, /tutor/next-chapter.

Always return structured Decisions answers only.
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


def build_evidence_hints(metrics: dict[str, Any], health: dict[str, Any]) -> dict[str, Any]:
    """Deterministic co-occurrence hints fed into Decisions (not the verdict)."""
    proxies = metrics.get("proxies") or {}
    counts = metrics.get("event_counts") or {}
    by_surface = metrics.get("by_surface") or {}
    concerns = health.get("concerns") or {}
    ttfa = proxies.get("time_to_first_answer_ms_avg")
    hints = {
        "concerns_true": [k for k, v in concerns.items() if v],
        "has_api_latency_events": int(counts.get(ux_metrics.EVENT_API_LATENCY) or 0) > 0,
        "demo_engage": int(proxies.get("demo_engagement_count") or 0),
        "mind_map_views": int(by_surface.get("mind") or by_surface.get("mind_map") or 0),
        "chapter_views": int(by_surface.get("chapter") or 0),
        "ttfa_ms": ttfa,
        "ttfa_elevated": (
            isinstance(ttfa, (int, float)) and float(ttfa) > 5000
        ),
        "rating_avg": proxies.get("explicit_rating_avg"),
        "abandon_per_session": proxies.get("chapter_abandon_per_session"),
        "retry_per_session": proxies.get("test_retry_per_session"),
    }
    return hints


def attribution_ready(attribution: dict[str, Any] | None) -> bool:
    """True only when a justified learning-blocker root cause is named."""
    if not isinstance(attribution, dict):
        return False
    root = str(attribution.get("root_cause") or "")
    if not root or root in {"unknown_needs_more_data", "click_preference_not_root"}:
        return False
    if attribution.get("is_shallow_fix"):
        return False
    if attribution.get("is_click_preference"):
        return False
    if not attribution.get("digs_past_symptom"):
        return False
    if not attribution.get("blocks_learning"):
        return False
    if not attribution.get("evidence_sufficient"):
        return False
    if not attribution.get("root_cause_justified"):
        return False
    evidence = str(attribution.get("evidence_chain") or "")
    if not evidence or evidence == "insufficient_evidence":
        return False
    return True


def attribute_drop(
    *,
    metrics: dict[str, Any],
    health: dict[str, Any],
    decision_fn: DecisionFn | None = None,
) -> dict[str, Any]:
    """Decisions: dig past symptoms to a named UX root cause + evidence chain."""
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
    surface_choices = [{"value": s, "description": f"Where symptom shows: {s}"} for s in surfaces[:12]]
    if "unknown" not in {c["value"] for c in surface_choices}:
        surface_choices.append({"value": "unknown", "description": "Unclear surface"})
    path_choices = [{"value": p, "description": f"Backend path involved: {p}"} for p in paths[:12]]
    if "unknown" not in {c["value"] for c in path_choices}:
        path_choices.append({"value": "unknown", "description": "Unclear backend path"})

    evidence_hints = build_evidence_hints(metrics, health)
    body = (
        "Diagnose the UX/product drop. Proxies and surface tags are SYMPTOMS only.\n"
        "Root cause = why the learner CANNOT LEARN or keeps REPEATING failures.\n"
        "NOT UI preference friction ('doesn't like clicking') or cosmetic click cuts.\n"
        "Reject shallow attribution that only restates the symptom "
        "(e.g. 'abandon on chapter' without a learning mechanism).\n"
        "Do NOT approve a patch-worthy diagnosis if evidence is thin.\n\n"
        f"HEALTH:\n{json.dumps({k: health.get(k) for k in ('healthy', 'concerns')}, indent=2)}\n\n"
        f"EVIDENCE HINTS (deterministic co-occurrence, not verdict):\n"
        f"{json.dumps(evidence_hints, indent=2)}\n\n"
        f"BY SURFACE:\n{json.dumps(metrics.get('by_surface') or {}, indent=2)}\n\n"
        f"BY BACKEND PATH:\n{json.dumps(metrics.get('by_backend_path') or {}, indent=2)}\n\n"
        f"PROXIES:\n{json.dumps(metrics.get('proxies') or {}, indent=2)}\n\n"
        f"EVENT COUNTS:\n{json.dumps(metrics.get('event_counts') or {}, indent=2)}\n"
    )
    decide = decision_fn or create_decision
    questions = [
        {
            "id": "symptom",
            "name": "symptom",
            "type": "choice",
            "question": "What is the primary first-order symptom (not the root cause)?",
            "choices": SYMPTOM_CHOICES,
        },
        {
            "id": "ui_surface",
            "name": "ui_surface",
            "type": "choice",
            "question": "Where does the symptom show up in the UI?",
            "choices": surface_choices,
        },
        {
            "id": "backend_path",
            "name": "backend_path",
            "type": "choice",
            "question": "Which backend path is implicated in the mechanism?",
            "choices": path_choices,
        },
        {
            "id": "root_cause",
            "name": "root_cause",
            "type": "choice",
            "question": (
                "What learning-blocker root cause explains why the learner cannot "
                "learn or keeps repeating failures? (Not click preference.)"
            ),
            "choices": ROOT_CAUSE_CHOICES,
        },
        {
            "id": "evidence_chain",
            "name": "evidence_chain",
            "type": "choice",
            "question": "Which evidence chain links symptom → learning mechanism → root cause?",
            "choices": EVIDENCE_CHAIN_CHOICES,
        },
        {
            "id": "digs_past_symptom",
            "name": "digs_past_symptom",
            "type": "predicate",
            "statement": (
                "Diagnosis digs past first-order metrics/surfaces into a named "
                "learning mechanism (not just 'abandon on chapter')."
            ),
        },
        {
            "id": "blocks_learning",
            "name": "blocks_learning",
            "type": "predicate",
            "statement": (
                "The named root cause explains blocked understanding or repeated "
                "failure — not mere UI preference / click annoyance."
            ),
        },
        {
            "id": "evidence_sufficient",
            "name": "evidence_sufficient",
            "type": "predicate",
            "statement": (
                "The evidence chain is sufficient to justify the named learning "
                "blocker this cycle (not speculation alone)."
            ),
        },
        {
            "id": "root_cause_justified",
            "name": "root_cause_justified",
            "type": "predicate",
            "statement": (
                "Root cause is a justified learning blocker and patch-worthy. "
                "False if unknown_needs_more_data, click_preference_not_root, or thin evidence."
            ),
        },
        {
            "id": "is_shallow_fix",
            "name": "is_shallow_fix",
            "type": "predicate",
            "statement": (
                "Would only be a shallow cosmetic fix (rename button / fewer clicks) "
                "without fixing why the learner cannot learn — reject."
            ),
        },
        {
            "id": "is_click_preference",
            "name": "is_click_preference",
            "type": "predicate",
            "statement": (
                "The diagnosis collapses to UI preference friction ('doesn't like "
                "clicking') rather than a learning blocker — reject as root cause."
            ),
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
        tags=["ux", "decisions", "root-cause"],
        metadata={"model": DECISIONS_MODEL},
        input={"surfaces": surfaces[:12], "paths": paths[:12]},
    ) as span:
        decision = decide(input=_decisions_input(body), questions=questions)
        by_name = _answers_by_name(decision)
        result = {
            "symptom": _choice_value(by_name.get("symptom")) or "unknown_symptom",
            "ui_surface": _choice_value(by_name.get("ui_surface")) or "unknown",
            "backend_path": _choice_value(by_name.get("backend_path")) or "unknown",
            "root_cause": _choice_value(by_name.get("root_cause")) or "unknown_needs_more_data",
            "evidence_chain": _choice_value(by_name.get("evidence_chain"))
            or "insufficient_evidence",
            "digs_past_symptom": _predicate_true(by_name.get("digs_past_symptom")),
            "blocks_learning": _predicate_true(by_name.get("blocks_learning")),
            "evidence_sufficient": _predicate_true(by_name.get("evidence_sufficient")),
            "root_cause_justified": _predicate_true(by_name.get("root_cause_justified")),
            "is_shallow_fix": _predicate_true(by_name.get("is_shallow_fix")),
            "is_click_preference": _predicate_true(by_name.get("is_click_preference")),
            "confidence_high": _predicate_true(by_name.get("confidence_high")),
            "evidence_hints": evidence_hints,
            "ready": False,
            "raw_answers": by_name,
            "model": DECISIONS_MODEL,
        }
        # Enforce gate in code — Decisions flags alone are not enough if inconsistent.
        if result["root_cause"] in {"unknown_needs_more_data", "click_preference_not_root"}:
            result["root_cause_justified"] = False
            result["blocks_learning"] = False
        if result["is_shallow_fix"] or result["is_click_preference"]:
            result["root_cause_justified"] = False
        if result["evidence_chain"] == "insufficient_evidence":
            result["evidence_sufficient"] = False
            result["root_cause_justified"] = False
        result["ready"] = attribution_ready(result)
        span.update(
            output={
                "symptom": result["symptom"],
                "root_cause": result["root_cause"],
                "ready": result["ready"],
                "blocks_learning": result["blocks_learning"],
                "is_shallow_fix": result["is_shallow_fix"],
            }
        )
    return result


def choose_lever(
    *,
    attribution: dict[str, Any],
    health: dict[str, Any],
    decision_fn: DecisionFn | None = None,
) -> dict[str, Any]:
    """Decisions: UI vs backend vs both + patch — only meaningful if root cause ready."""
    ready = attribution_ready(attribution)
    body = (
        "Choose the change lever ONLY if a learning-blocker root cause is justified.\n"
        "If attribution is shallow, click-preference, or evidence-thin, set act_now=false "
        "and prefer defer_for_evidence.\n"
        "Patch must fix why the learner cannot learn / keeps failing — NOT cosmetic "
        "click reduction.\n\n"
        f"ATTRIBUTION_READY={ready}\n"
        f"ATTRIBUTION:\n{json.dumps({k: attribution.get(k) for k in ('symptom', 'ui_surface', 'backend_path', 'root_cause', 'evidence_chain', 'digs_past_symptom', 'blocks_learning', 'evidence_sufficient', 'root_cause_justified', 'is_shallow_fix', 'is_click_preference', 'ready')}, indent=2, default=str)}\n\n"
        f"HEALTH CONCERNS:\n{json.dumps(health.get('concerns') or {}, indent=2)}\n"
    )
    decide = decision_fn or create_decision
    questions = [
        {
            "id": "target",
            "name": "target",
            "type": "choice",
            "question": "Should this cycle change product UI, backend/pedagogy path, or both?",
            "choices": [
                {"value": "ui", "description": "Frontend product surfaces that teach / orient"},
                {"value": "backend", "description": "Tutor path / retrieve / scoring / content gen"},
                {"value": "both", "description": "Coordinated product + pedagogy change"},
            ],
        },
        {
            "id": "patch",
            "name": "patch",
            "type": "choice",
            "question": "Which patch fixes the named LEARNING BLOCKER (not click preference)?",
            "choices": [
                {
                    "value": "focus_gap_topics",
                    "description": "Root: unaddressed_concept_gap — force chapters onto gap topics",
                },
                {
                    "value": "strengthen_explanations",
                    "description": "Root: weak_explanatory_content — deepen mechanism teaching",
                },
                {
                    "value": "retune_paper_pair",
                    "description": "Root: wrong_paper_pair — better doc/subject pairing for the gap",
                },
                {
                    "value": "improve_learning_feedback",
                    "description": "Root: feedback_gap_blocks_learning — usable insight without breaking N+2",
                },
                {
                    "value": "fix_graph_mastery_signal",
                    "description": "Root: graph_misrepresents_mastery — fix node/edge study priority",
                },
                {
                    "value": "teach_via_demo",
                    "description": "Root: demo_fails_to_teach — demos that build algorithm intuition",
                },
                {
                    "value": "improve_grounding_for_gaps",
                    "description": "Root: retrieve_grounds_poorly — ground chapters on failed concepts",
                },
                {
                    "value": "restore_practice_loop",
                    "description": "Root: practice_loop_broken — fix errors/latency that block attempts",
                },
                {
                    "value": "gate_content_on_mastery",
                    "description": "Root: content_before_mastery — do not advance past unmastered prereqs",
                },
                {
                    "value": "defer_for_evidence",
                    "description": "Do not patch — gather more learning-blocker evidence first",
                },
            ],
        },
        {
            "id": "addresses_root_cause",
            "name": "addresses_root_cause",
            "type": "predicate",
            "statement": (
                "Chosen patch addresses the named learning-blocker root cause "
                "(not cosmetic click reduction)."
            ),
        },
        {
            "id": "shallow_rejected",
            "name": "shallow_rejected",
            "type": "predicate",
            "statement": (
                "Correctly rejecting a shallow button/click-preference fix because "
                "the learning-blocker root cause is missing or unjustified."
            ),
        },
        {
            "id": "act_now",
            "name": "act_now",
            "type": "predicate",
            "statement": (
                "Open a PR suggestion ONLY if learning-blocker root cause is justified, "
                "evidence sufficient, patch addresses it, and not shallow/click-preference."
            ),
        },
    ]
    with traced_span(
        "ux.lever",
        trace_name="ux-improve-lever",
        tags=["ux", "decisions", "root-cause"],
        metadata={"model": DECISIONS_MODEL},
        input={
            "surface": attribution.get("ui_surface"),
            "root_cause": attribution.get("root_cause"),
            "ready": ready,
        },
    ) as span:
        decision = decide(input=_decisions_input(body), questions=questions)
        by_name = _answers_by_name(decision)
        patch = _choice_value(by_name.get("patch")) or "defer_for_evidence"
        addresses = _predicate_true(by_name.get("addresses_root_cause"))
        act_now = _predicate_true(by_name.get("act_now"))
        # Hard gates: never act on shallow / unready attribution.
        if not ready or patch == "defer_for_evidence" or not addresses:
            act_now = False
            if not ready:
                patch = "defer_for_evidence"
        result = {
            "target": _choice_value(by_name.get("target")) or "ui",
            "patch": patch,
            "addresses_root_cause": addresses and ready and patch != "defer_for_evidence",
            "shallow_rejected": _predicate_true(by_name.get("shallow_rejected")) or not ready,
            "act_now": act_now,
            "raw_answers": by_name,
            "model": DECISIONS_MODEL,
        }
        span.update(output=result)
    return result


_PATCH_BLURBS = {
    "focus_gap_topics": "Teach the unaddressed concept gap — chapters must hit gap topics.",
    "strengthen_explanations": "Strengthen mechanism explanations so retries gain insight.",
    "retune_paper_pair": "Retune boot doc/subject pairing to the learner's actual gap.",
    "improve_learning_feedback": "Restore usable learning feedback without breaking N+2 coaching.",
    "fix_graph_mastery_signal": "Fix mind-graph mastery/prereq signals that misdirect study.",
    "teach_via_demo": "Make demos teach the failing algorithm intuition.",
    "improve_grounding_for_gaps": "Ground chapter gen on concepts the learner keeps missing.",
    "restore_practice_loop": "Unblock practice attempts (errors/latency that stop learning).",
    "gate_content_on_mastery": "Gate advancement on mastery — stop content-before-mastery.",
    "defer_for_evidence": "Defer — learning-blocker root cause not justified yet.",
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
        "(no free-form prose generation). Proposal MUST restate root cause + "
        "evidence chain. Reject if this would be a shallow button-only fix.\n\n"
        f"healthy={health.get('healthy')}\n"
        f"concerns={json.dumps(health.get('concerns') or {})}\n"
        f"attribution={json.dumps({k: attribution.get(k) for k in ('symptom', 'ui_surface', 'backend_path', 'root_cause', 'evidence_chain', 'ready')})}\n"
        f"lever={json.dumps({k: lever.get(k) for k in ('target', 'patch', 'act_now', 'addresses_root_cause')})}\n"
        f"proxies={json.dumps(metrics.get('proxies') or {})}\n"
        f"candidate_files={json.dumps(files)}\n"
    )
    decide = decision_fn or create_decision
    questions = [
        {
            "id": "primary_file",
            "name": "primary_file",
            "type": "choice",
            "question": "Which file should be the primary edit for this root-cause patch?",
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
            "statement": "This patch should include user-visible copy / guidance changes tied to root cause.",
        },
        {
            "id": "layout_change",
            "name": "layout_change",
            "type": "predicate",
            "statement": "This patch should include layout / interaction structure changes tied to root cause.",
        },
        {
            "id": "api_change",
            "name": "api_change",
            "type": "predicate",
            "statement": "This patch should include backend API or tutor-path changes tied to root cause.",
        },
        {
            "id": "not_shallow_button_fix",
            "name": "not_shallow_button_fix",
            "type": "predicate",
            "statement": (
                "This proposal is NOT a shallow rename-the-button fix; it names and "
                "targets a justified root cause with an evidence chain."
            ),
        },
    ]
    with traced_span(
        "ux.proposal",
        trace_name="ux-improve-proposal",
        tags=["ux", "decisions", "root-cause"],
        metadata={"model": DECISIONS_MODEL},
        input={"patch": patch, "target": target, "root_cause": attribution.get("root_cause")},
    ) as span:
        decision = decide(input=_decisions_input(body), questions=questions)
        by_name = _answers_by_name(decision)
        primary_file = _choice_value(by_name.get("primary_file")) or (files[0] if files else "frontend/app.js")
        acceptance = _choice_value(by_name.get("acceptance")) or "completion_up"
        urgency = _choice_value(by_name.get("urgency")) or "medium"
        copy_change = _predicate_true(by_name.get("copy_change"))
        layout_change = _predicate_true(by_name.get("layout_change"))
        api_change = _predicate_true(by_name.get("api_change"))
        not_shallow = _predicate_true(by_name.get("not_shallow_button_fix"))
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
            symptom=str(attribution.get("symptom") or ""),
            root_cause=str(attribution.get("root_cause") or ""),
            evidence_chain=str(attribution.get("evidence_chain") or ""),
        )
        proposal = {
            "title": f"ux: {attribution.get('root_cause')} → {patch}",
            "target": target,
            "patch": patch,
            "ui_surface": surface,
            "backend_path": attribution.get("backend_path"),
            "symptom": attribution.get("symptom"),
            "root_cause": attribution.get("root_cause"),
            "evidence_chain": attribution.get("evidence_chain"),
            "primary_file": primary_file,
            "acceptance": acceptance,
            "urgency": urgency,
            "copy_change": copy_change,
            "layout_change": layout_change,
            "api_change": api_change,
            "not_shallow_button_fix": not_shallow,
            "summary_md": summary_md,
            "files_hint": files,
            "model": DECISIONS_MODEL,
            "raw_answers": by_name,
        }
        span.update(
            output={
                "title": proposal["title"],
                "primary_file": primary_file,
                "root_cause": proposal["root_cause"],
                "not_shallow": not_shallow,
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
    symptom: str = "",
    root_cause: str = "",
    evidence_chain: str = "",
) -> str:
    blurb = _PATCH_BLURBS.get(patch, patch)
    scopes = []
    if copy_change:
        scopes.append("copy/guidance")
    if layout_change:
        scopes.append("layout/interaction")
    if api_change:
        scopes.append("backend API/path")
    scope_line = ", ".join(scopes) if scopes else "scoped root-cause fix"
    return "\n".join(
        [
            "## Root cause (required)",
            f"- Symptom (first-order): `{symptom or 'n/a'}`",
            f"- Root cause: `{root_cause or 'n/a'}`",
            f"- Evidence chain: `{evidence_chain or 'n/a'}`",
            f"- Surface `{surface}`; path `{backend_path}`",
            "",
            "## Problem proxies",
            f"- Concerns: `{json.dumps(concerns)}`",
            f"- Proxies: `{json.dumps(proxies)}`",
            "",
            "## Change (must address root cause)",
            f"- Patch lever: `{patch}` — {blurb}",
            f"- Target: `{target}`",
            f"- Primary file: `{primary_file}`",
            f"- Files hint: {', '.join(f'`{f}`' for f in files) or '_n/a_'}",
            f"- Scope flags: {scope_line}",
            f"- Urgency: `{urgency}`",
            "",
            "## Acceptance",
            f"- Gate metric: `{acceptance}` vs prior UX snapshot",
            "- Reject click-preference / shallow button cosmetics — fix learning blockers",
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

    # Heuristic learning-blocker mapping (not click friction).
    if "retry" in unhealthy_bits:
        symptom, root, evidence, patch = (
            "high_retry",
            "feedback_gap_blocks_learning",
            "retry_without_insight_gain",
            "improve_learning_feedback",
        )
    elif "abandon" in unhealthy_bits and "ttfa" in unhealthy_bits:
        symptom, root, evidence, patch = (
            "chapter_abandon",
            "practice_loop_broken",
            "latency_prevents_attempts",
            "restore_practice_loop",
        )
    elif "abandon" in unhealthy_bits:
        symptom, root, evidence, patch = (
            "chapter_abandon",
            "unaddressed_concept_gap",
            "same_topic_miss_cluster",
            "focus_gap_topics",
        )
    elif "ttfa" in unhealthy_bits:
        symptom, root, evidence, patch = (
            "slow_ttfa",
            "practice_loop_broken",
            "latency_prevents_attempts",
            "restore_practice_loop",
        )
    elif "completion" in unhealthy_bits:
        symptom, root, evidence, patch = (
            "low_completion",
            "weak_explanatory_content",
            "retry_without_insight_gain",
            "strengthen_explanations",
        )
    else:
        symptom, root, evidence, patch = (
            "unknown_symptom",
            "unknown_needs_more_data",
            "insufficient_evidence",
            "defer_for_evidence",
        )

    ready_like = bool(unhealthy_bits) and root != "unknown_needs_more_data"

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
                    p = 0.8 if key in unhealthy_bits else 0.2
                elif name in {
                    "digs_past_symptom",
                    "blocks_learning",
                    "evidence_sufficient",
                    "root_cause_justified",
                    "confidence_high",
                    "addresses_root_cause",
                    "not_shallow_button_fix",
                    "root_cause_named",
                }:
                    p = 0.85 if ready_like else 0.2
                elif name in {"is_shallow_fix", "is_click_preference", "shallow_rejected"}:
                    p = 0.15 if ready_like else 0.8
                elif name == "act_now":
                    p = 0.85 if ready_like else 0.15
                elif name == "approve":
                    p = 0.75 if ready_like else 0.2
                elif name == "scope_ok":
                    p = 0.9
                elif name == "copy_change":
                    p = 0.7 if patch in {"strengthen_explanations", "improve_learning_feedback"} else 0.3
                elif name == "layout_change":
                    p = 0.6 if patch in {"fix_graph_mastery_signal", "teach_via_demo"} else 0.25
                elif name == "api_change":
                    p = 0.8 if patch in {
                        "restore_practice_loop",
                        "improve_grounding_for_gaps",
                        "focus_gap_topics",
                        "gate_content_on_mastery",
                    } else 0.25
                else:
                    p = 0.5
                answers.append({"type": "predicate", "name": name, "probability": p})
            elif qtype == "choice":
                choices = q.get("choices") or []
                values = [c.get("value") for c in choices]
                prefer_map = {
                    "symptom": symptom,
                    "ui_surface": surface,
                    "backend_path": path,
                    "root_cause": root,
                    "evidence_chain": evidence,
                    "target": "both" if patch.startswith(("focus_", "improve_", "restore_", "gate_")) else "ui",
                    "patch": patch,
                    "risk": "low",
                    "primary_file": (
                        "backend/tutor.py"
                        if patch
                        in {
                            "focus_gap_topics",
                            "strengthen_explanations",
                            "improve_learning_feedback",
                            "improve_grounding_for_gaps",
                            "restore_practice_loop",
                            "gate_content_on_mastery",
                            "retune_paper_pair",
                        }
                        else "frontend/app.js"
                    ),
                    "acceptance": (
                        "retry_down"
                        if "retry" in unhealthy_bits
                        else (
                            "abandon_down"
                            if "abandon" in unhealthy_bits
                            else (
                                "ttfa_down"
                                if "ttfa" in unhealthy_bits
                                else "completion_up"
                            )
                        )
                    ),
                    "urgency": "high" if unhealthy_bits else "low",
                }
                prefer = prefer_map.get(name)
                if prefer is not None and prefer in values:
                    value = prefer
                else:
                    value = values[0] if values else "unknown"
                answers.append(
                    {"type": "choice", "name": name, "choice": value, "confidence": 0.65}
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
    result["attribution"] = attribution

    # Hard skip: no learning-blocker root cause → no shallow patch.
    if not attribution_ready(attribution):
        result["status"] = "shallow_attribution_skip"
        result["message"] = (
            "Skipped patch: need a justified learning-blocker root cause with "
            "evidence (not symptom-only or click-preference friction)."
        )
        result["lever"] = {
            "target": "ui",
            "patch": "defer_for_evidence",
            "act_now": False,
            "addresses_root_cause": False,
            "shallow_rejected": True,
            "model": DECISIONS_MODEL,
        }
        return result

    lever = choose_lever(attribution=attribution, health=health, decision_fn=decision_fn)
    result["lever"] = lever

    if not lever.get("act_now"):
        result["status"] = "wait_more_data"
        result["message"] = (
            "Decisions deferred action — root cause not patch-ready or evidence thin."
        )
        return result

    proposal = draft_proposal(
        metrics=metrics,
        health=health,
        attribution=attribution,
        lever=lever,
        decision_fn=decision_fn,
    )
    result["proposal"] = proposal
    if not proposal.get("not_shallow_button_fix"):
        result["status"] = "shallow_attribution_skip"
        result["message"] = "Skipped: proposal failed not_shallow_button_fix gate."
        return result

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
    if dry_run:
        result["status"] = "dry_run_complete"
        result["message"] = (
            "Dry-run / heuristic gate only — not a live gpt-6-luna approval; "
            "merge_allowed stays false."
        )
    else:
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
        if not attribution_ready(attr):
            return {
                "attribution": attr,
                "lever": {
                    "patch": "defer_for_evidence",
                    "act_now": False,
                    "shallow_rejected": True,
                    "addresses_root_cause": False,
                },
            }
        lever = choose_lever(attribution=attr, health=state["health_detail"])
        return {"attribution": attr, "lever": lever}

    def node_proposal(state: UXImproveState) -> UXImproveState:
        if state.get("healthy") and not force:
            return {}
        attr = state.get("attribution") or {}
        if not attribution_ready(attr):
            return {}
        lever = state.get("lever") or {}
        if not lever.get("act_now"):
            return {}
        prop = draft_proposal(
            metrics=state["metrics"],
            health=state["health_detail"],
            attribution=attr,
            lever=lever,
        )
        return {"proposal": prop}

    def node_gate(state: UXImproveState) -> UXImproveState:
        if skip_pr or not state.get("proposal"):
            return {"skip_pr": True}
        if state.get("healthy") and not force:
            return {}
        if not attribution_ready(state.get("attribution") or {}):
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
    elif out.get("attribution") and not attribution_ready(out.get("attribution") or {}):
        out["status"] = "shallow_attribution_skip"
        out["message"] = (
            "Skipped patch: need a justified learning-blocker root cause with evidence."
        )
    elif out.get("pr_gate"):
        if dry_run:
            out["status"] = "dry_run_complete"
            out["message"] = (
                "Dry-run / heuristic gate only — not a live gpt-6-luna approval; "
                "merge_allowed stays false."
            )
        else:
            out["status"] = "approved" if out["pr_gate"].get("approved") else "rejected"
    elif out.get("proposal"):
        out["status"] = "proposal_only"
    elif out.get("lever") and not (out.get("lever") or {}).get("act_now"):
        out["status"] = "wait_more_data"
    else:
        out["status"] = "incomplete"
    out["model"] = DECISIONS_MODEL
    return dict(out)
