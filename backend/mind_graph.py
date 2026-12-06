"""Graph-based knowledge memory for the adaptive tutor.

Nodes = concepts/topics with mastery ratings.
Edges = prereq | related | mastery links (Decisions-authored + heuristic seed).
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

DecisionFn = Callable[..., dict[str, Any]]

EDGE_RELS = ("prereq", "related", "mastery")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def node_id_for(label: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (label or "").strip().lower()).strip("-")
    return f"n_{slug or uuid.uuid4().hex[:8]}"


def empty_graph(subject: str | None = None) -> dict[str, Any]:
    g: dict[str, Any] = {
        "nodes": [],
        "edges": [],
        "growth_areas": [],
        "needs_remediation": False,
        "updated_at": _utc_now(),
    }
    if subject:
        g["subject"] = subject
    return g


def ensure_graph(raw: dict[str, Any] | None, *, subject: str | None = None) -> dict[str, Any]:
    """Normalize legacy flat mind maps into a graph."""
    if not raw:
        return empty_graph(subject)
    nodes = list(raw.get("nodes") or [])
    edges = list(raw.get("edges") or [])
    normalized_nodes = []
    for n in nodes:
        if not isinstance(n, dict):
            continue
        label = str(n.get("label") or n.get("topic") or "").strip()
        if not label:
            continue
        nid = str(n.get("id") or node_id_for(label))
        understanding = float(n.get("understanding") if n.get("understanding") is not None else n.get("mastery") or 0)
        status = n.get("status") or (
            "known" if understanding >= 0.66 else ("learning" if understanding >= 0.33 else "gap")
        )
        normalized_nodes.append(
            {
                "id": nid,
                "label": label,
                "kind": n.get("kind") or "concept",
                "understanding": understanding,
                "mastery": float(n.get("mastery") if n.get("mastery") is not None else understanding),
                "status": status,
                "source": n.get("source") or "unknown",
            }
        )
    # Drop edges that reference missing nodes.
    ids = {n["id"] for n in normalized_nodes}
    normalized_edges = []
    for e in edges:
        if not isinstance(e, dict):
            continue
        src, tgt = e.get("source"), e.get("target")
        rel = str(e.get("rel") or "related")
        if src in ids and tgt in ids and rel in EDGE_RELS:
            normalized_edges.append(
                {
                    "id": e.get("id") or f"e_{uuid.uuid4().hex[:8]}",
                    "source": src,
                    "target": tgt,
                    "rel": rel,
                    "weight": float(e.get("weight") or 0.5),
                }
            )
    return {
        "nodes": normalized_nodes,
        "edges": normalized_edges,
        "growth_areas": list(raw.get("growth_areas") or []),
        "needs_remediation": bool(raw.get("needs_remediation")),
        "subject": raw.get("subject") or subject,
        "updated_at": raw.get("updated_at") or _utc_now(),
    }


def upsert_node(
    graph: dict[str, Any],
    *,
    label: str,
    understanding: float,
    source: str,
    kind: str = "concept",
) -> dict[str, Any]:
    graph = ensure_graph(graph)
    label = label.strip()
    nid = node_id_for(label)
    understanding = max(0.0, min(1.0, float(understanding)))
    status = (
        "known" if understanding >= 0.66 else ("learning" if understanding >= 0.33 else "gap")
    )
    nodes = list(graph.get("nodes") or [])
    found = False
    for n in nodes:
        if n.get("id") == nid or str(n.get("label") or "").lower() == label.lower():
            n["id"] = nid
            n["label"] = label
            n["understanding"] = understanding
            n["mastery"] = understanding
            n["status"] = status
            n["source"] = source
            n["kind"] = kind
            found = True
            break
    if not found:
        nodes.append(
            {
                "id": nid,
                "label": label,
                "kind": kind,
                "understanding": understanding,
                "mastery": understanding,
                "status": status,
                "source": source,
            }
        )
    graph["nodes"] = nodes
    graph["updated_at"] = _utc_now()
    return graph


def upsert_edge(
    graph: dict[str, Any],
    *,
    source_label: str,
    target_label: str,
    rel: str,
    weight: float = 0.7,
) -> dict[str, Any]:
    graph = ensure_graph(graph)
    if rel not in EDGE_RELS:
        rel = "related"
    src = node_id_for(source_label)
    tgt = node_id_for(target_label)
    if src == tgt:
        return graph
    # Ensure endpoints exist as stubs if needed.
    labels = {n.get("id"): n.get("label") for n in graph.get("nodes") or []}
    if src not in labels:
        graph = upsert_node(graph, label=source_label, understanding=0.0, source="edge_stub")
    if tgt not in labels:
        graph = upsert_node(graph, label=target_label, understanding=0.0, source="edge_stub")

    edges = list(graph.get("edges") or [])
    for e in edges:
        if e.get("source") == src and e.get("target") == tgt:
            e["rel"] = rel
            e["weight"] = float(weight)
            graph["edges"] = edges
            graph["updated_at"] = _utc_now()
            return graph
    edges.append(
        {
            "id": f"e_{uuid.uuid4().hex[:8]}",
            "source": src,
            "target": tgt,
            "rel": rel,
            "weight": float(weight),
        }
    )
    graph["edges"] = edges
    graph["updated_at"] = _utc_now()
    return graph


def _answers_by_name(decision: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for ans in decision.get("answers") or []:
        if isinstance(ans, dict) and ans.get("name"):
            out[str(ans["name"])] = ans
    return out


def seed_chain_edges(graph: dict[str, Any], labels: list[str]) -> dict[str, Any]:
    """Heuristic related-chain until Decisions refines relations."""
    for a, b in zip(labels, labels[1:]):
        graph = upsert_edge(graph, source_label=a, target_label=b, rel="related", weight=0.45)
    return graph


def decisions_update_graph(
    graph: dict[str, Any],
    *,
    subject: str,
    ratings: list[dict[str, Any]],
    decision_fn: DecisionFn,
    source: str = "diagnostic",
) -> dict[str, Any]:
    """Upsert nodes from ratings; Decisions picks growth + edge relations."""
    graph = ensure_graph(graph, subject=subject)
    labels: list[str] = []
    for r in ratings:
        label = str(r.get("topic") or "").strip()
        if not label:
            continue
        graph = upsert_node(
            graph,
            label=label,
            understanding=float(r.get("understanding") or 0),
            source=source,
        )
        if label not in labels:
            labels.append(label)

    if len(labels) >= 2:
        graph = seed_chain_edges(graph, labels)

    weak = [
        str(n.get("label"))
        for n in graph.get("nodes") or []
        if n.get("status") in {"gap", "learning"} and n.get("label")
    ] or labels[:3]

    growth_choices = [{"value": t, "description": f"Prioritize growth in {t}."} for t in weak[:6]]
    growth_choices.append(
        {"value": "balanced_review", "description": "No single weak area; review evenly."}
    )

    # Ask Decisions for edge types on up to 4 consecutive pairs.
    pair_questions = []
    pairs = list(zip(labels, labels[1:]))[:4]
    for i, (a, b) in enumerate(pairs):
        pair_questions.append(
            {
                "type": "choice",
                "name": f"edge_{i}",
                "instructions": (
                    f"How should the knowledge graph link '{a}' → '{b}' for this learner? "
                    "prereq = a is prerequisite for b; related = associated; "
                    "mastery = a mastery transfers to b; none = no useful link."
                ),
                "choices": [
                    {"value": "prereq", "description": f"'{a}' is a prerequisite for '{b}'."},
                    {"value": "related", "description": f"'{a}' and '{b}' are related concepts."},
                    {"value": "mastery", "description": f"Mastery of '{a}' transfers toward '{b}'."},
                    {"value": "none", "description": "No edge."},
                ],
            }
        )

    questions: list[dict[str, Any]] = [
        {
            "type": "choice",
            "name": "primary_growth_area",
            "instructions": "Which concept node should the learner grow first?",
            "choices": growth_choices,
        },
        {
            "type": "predicate",
            "name": "needs_remediation",
            "instructions": (
                "Do graph gaps / shallow noob-level answers need remediation before advancing?"
            ),
        },
        *pair_questions,
    ]

    evidence = {
        "subject": subject,
        "nodes": [
            {
                "id": n.get("id"),
                "label": n.get("label"),
                "understanding": n.get("understanding"),
                "status": n.get("status"),
            }
            for n in graph.get("nodes") or []
        ],
        "existing_edges": graph.get("edges") or [],
        "ratings": [
            {
                "topic": r.get("topic"),
                "passed": r.get("passed"),
                "understanding": r.get("understanding"),
            }
            for r in ratings
        ],
    }

    decision = decision_fn(
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "Update the learner knowledge graph: node mastery already reflected "
                            "in evidence. Choose growth focus and edge relation types."
                        ),
                    },
                    {"type": "input_json", "data": evidence},
                ],
            }
        ],
        questions=questions,
    )
    by_name = _answers_by_name(decision)
    growth = by_name.get("primary_growth_area") or {}
    growth_area = (
        str(growth.get("choice"))
        if growth.get("type") == "choice" and growth.get("choice") is not None
        else (weak[0] if weak else "balanced_review")
    )
    needs = by_name.get("needs_remediation") or {}
    needs_remediation = (
        needs.get("type") == "predicate" and float(needs.get("probability") or 0) >= 0.5
    )

    for i, (a, b) in enumerate(pairs):
        ans = by_name.get(f"edge_{i}") or {}
        rel = (
            str(ans.get("choice"))
            if ans.get("type") == "choice" and ans.get("choice") is not None
            else "related"
        )
        if rel == "none":
            # Remove heuristic edge if Decisions rejects it.
            sid, tid = node_id_for(a), node_id_for(b)
            graph["edges"] = [
                e
                for e in (graph.get("edges") or [])
                if not (e.get("source") == sid and e.get("target") == tid)
            ]
            continue
        if rel not in EDGE_RELS:
            rel = "related"
        weight = 0.85 if rel == "prereq" else (0.75 if rel == "mastery" else 0.55)
        graph = upsert_edge(graph, source_label=a, target_label=b, rel=rel, weight=weight)

    graph["growth_areas"] = [growth_area] if growth_area != "balanced_review" else weak[:3]
    graph["needs_remediation"] = needs_remediation
    graph["subject"] = subject
    graph["updated_at"] = _utc_now()
    return graph


def public_graph(graph: dict[str, Any] | None) -> dict[str, Any]:
    g = ensure_graph(graph)
    return {
        "nodes": g.get("nodes") or [],
        "edges": g.get("edges") or [],
        "growth_areas": g.get("growth_areas") or [],
        "needs_remediation": bool(g.get("needs_remediation")),
        "subject": g.get("subject"),
        "updated_at": g.get("updated_at"),
    }
