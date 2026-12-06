"""Graph-based knowledge memory for the adaptive tutor.

Nodes = concepts/topics with mastery ratings and optional ``paper_id``.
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


def node_id_for(label: str, *, paper_id: str | None = None) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (label or "").strip().lower()).strip("-")
    base = f"n_{slug or uuid.uuid4().hex[:8]}"
    if paper_id:
        pslug = re.sub(r"[^a-z0-9]+", "-", paper_id.strip().lower()).strip("-")
        return f"{base}__{pslug}"[:96]
    return base


def empty_graph(subject: str | None = None) -> dict[str, Any]:
    g: dict[str, Any] = {
        "nodes": [],
        "edges": [],
        "growth_areas": [],
        "needs_remediation": False,
        "paper_mastery": {},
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
        paper_id = n.get("paper_id")
        paper_id = str(paper_id).strip() if paper_id else None
        nid = str(n.get("id") or node_id_for(label, paper_id=paper_id))
        understanding = float(
            n.get("understanding") if n.get("understanding") is not None else n.get("mastery") or 0
        )
        status = n.get("status") or (
            "known" if understanding >= 0.66 else ("learning" if understanding >= 0.33 else "gap")
        )
        normalized_nodes.append(
            {
                "id": nid,
                "label": label,
                "kind": n.get("kind") or "concept",
                "paper_id": paper_id,
                "understanding": understanding,
                "mastery": float(
                    n.get("mastery") if n.get("mastery") is not None else understanding
                ),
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
        "paper_mastery": dict(raw.get("paper_mastery") or {}),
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
    paper_id: str | None = None,
    preserve_mastery: bool = False,
) -> dict[str, Any]:
    graph = ensure_graph(graph)
    label = label.strip()
    paper_id = str(paper_id).strip() if paper_id else None
    nid = node_id_for(label, paper_id=paper_id)
    understanding = max(0.0, min(1.0, float(understanding)))
    nodes = list(graph.get("nodes") or [])
    found = False
    for n in nodes:
        same_id = n.get("id") == nid
        same_label = str(n.get("label") or "").lower() == label.lower() and (
            (n.get("paper_id") or None) == paper_id
        )
        if same_id or same_label:
            if preserve_mastery:
                understanding = max(
                    understanding,
                    float(n.get("understanding") if n.get("understanding") is not None else n.get("mastery") or 0),
                )
            status = (
                "known"
                if understanding >= 0.66
                else ("learning" if understanding >= 0.33 else "gap")
            )
            n["id"] = nid
            n["label"] = label
            n["understanding"] = understanding
            n["mastery"] = understanding
            n["status"] = status
            # Keep prior source if we only merged a seed without new assessment.
            if not preserve_mastery or not n.get("source"):
                n["source"] = source
            elif source and source != n.get("source"):
                n["source"] = f"{n.get('source')}+{source}"
            n["kind"] = n.get("kind") or kind
            if kind == "paper":
                n["kind"] = "paper"
            n["paper_id"] = paper_id
            found = True
            break
    if not found:
        status = (
            "known"
            if understanding >= 0.66
            else ("learning" if understanding >= 0.33 else "gap")
        )
        nodes.append(
            {
                "id": nid,
                "label": label,
                "kind": kind,
                "paper_id": paper_id,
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
    paper_id: str | None = None,
) -> dict[str, Any]:
    graph = ensure_graph(graph)
    if rel not in EDGE_RELS:
        rel = "related"
    src = node_id_for(source_label, paper_id=paper_id)
    tgt = node_id_for(target_label, paper_id=paper_id)
    if src == tgt:
        return graph
    # Ensure endpoints exist as stubs if needed.
    labels = {n.get("id"): n.get("label") for n in graph.get("nodes") or []}
    if src not in labels:
        graph = upsert_node(
            graph,
            label=source_label,
            understanding=0.0,
            source="edge_stub",
            paper_id=paper_id,
        )
    if tgt not in labels:
        graph = upsert_node(
            graph,
            label=target_label,
            understanding=0.0,
            source="edge_stub",
            paper_id=paper_id,
        )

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


def _concept_nodes_for_paper(graph: dict[str, Any], paper_id: str) -> list[dict[str, Any]]:
    """Concept/method/result nodes only — exclude ``kind=paper`` hubs (mastery 0 stubs)."""
    return [
        n
        for n in (graph.get("nodes") or [])
        if str(n.get("paper_id") or "") == str(paper_id)
        and str(n.get("kind") or "concept") != "paper"
    ]


def paper_mastery_pct(graph: dict[str, Any] | None, paper_id: str) -> float:
    """Mean *concept* mastery for a paper (0–1). Falls back to paper_mastery map.

    Paper hub nodes are excluded so a permanent 0 hub cannot dilute gates.
    """
    g = ensure_graph(graph)
    nodes = _concept_nodes_for_paper(g, paper_id)
    if nodes:
        return sum(float(n.get("mastery") or 0) for n in nodes) / len(nodes)
    stored = (g.get("paper_mastery") or {}).get(paper_id)
    if stored is not None:
        return float(stored)
    return 0.0


def recompute_paper_mastery(graph: dict[str, Any]) -> dict[str, Any]:
    g = ensure_graph(graph)
    by_paper: dict[str, list[float]] = {}
    for n in g.get("nodes") or []:
        pid = n.get("paper_id")
        if not pid:
            continue
        if str(n.get("kind") or "concept") == "paper":
            continue
        by_paper.setdefault(str(pid), []).append(float(n.get("mastery") or 0))
    g["paper_mastery"] = {
        pid: (sum(vals) / len(vals) if vals else 0.0) for pid, vals in by_paper.items()
    }
    g["updated_at"] = _utc_now()
    return g


def _answers_by_name(decision: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for ans in decision.get("answers") or []:
        if isinstance(ans, dict) and ans.get("name"):
            out[str(ans["name"])] = ans
    return out


def seed_chain_edges(
    graph: dict[str, Any],
    labels: list[str],
    *,
    paper_id: str | None = None,
) -> dict[str, Any]:
    """Heuristic related-chain until Decisions refines relations."""
    for a, b in zip(labels, labels[1:]):
        graph = upsert_edge(
            graph,
            source_label=a,
            target_label=b,
            rel="related",
            weight=0.45,
            paper_id=paper_id,
        )
    return graph


def apply_root_cause_diagnoses(
    graph: dict[str, Any] | None,
    diagnoses: list[dict[str, Any]] | None,
    *,
    mental_model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Mutate the knowledge graph to fix named learning gaps (not UX friction).

    | Cause | Graph fix |
    |-------|-----------|
    | missing_prereq | Upsert focus node; strengthen ``prereq`` edge focus→topic |
    | wrong_mental_model | Mark topic as gap/rebuild; drop stale related edges; contrast link |
    | shallow_pattern | Keep topic in ``learning``/gap; flag needs_remediation |
    | paper_gap | Re-seed that paper's concept nodes from mental model |
    """
    graph = ensure_graph(graph)
    if not diagnoses:
        return graph

    paper_gaps: list[str] = []
    for d in diagnoses:
        if not isinstance(d, dict):
            continue
        cause = str(d.get("root_cause") or "")
        topic = str(d.get("topic") or "").strip()
        focus = str(d.get("remediation_focus") or "").strip()
        paper_id = d.get("paper_id")
        paper_id = str(paper_id).strip() if paper_id else None

        if cause == "missing_prereq":
            prereq = focus or topic
            if prereq:
                graph = upsert_node(
                    graph,
                    label=prereq,
                    understanding=0.15,
                    source="root_cause_missing_prereq",
                    paper_id=paper_id,
                )
            if prereq and topic and prereq.lower() != topic.lower():
                graph = upsert_edge(
                    graph,
                    source_label=prereq,
                    target_label=topic,
                    rel="prereq",
                    weight=0.92,
                    paper_id=paper_id,
                )
            if topic:
                # Topic stays weak until prereq is taught.
                graph = upsert_node(
                    graph,
                    label=topic,
                    understanding=0.2,
                    source="root_cause_missing_prereq",
                    paper_id=paper_id,
                )
            graph["needs_remediation"] = True

        elif cause == "wrong_mental_model":
            if topic:
                graph = upsert_node(
                    graph,
                    label=topic,
                    understanding=0.1,
                    source="root_cause_wrong_mental_model",
                    paper_id=paper_id,
                )
                tid = node_id_for(topic, paper_id=paper_id)
                # Drop stale related edges touching this topic so structure can rebuild.
                graph["edges"] = [
                    e
                    for e in (graph.get("edges") or [])
                    if not (
                        e.get("rel") == "related"
                        and (e.get("source") == tid or e.get("target") == tid)
                    )
                ]
            if focus and topic and focus.lower() != topic.lower():
                # Contrast link: correct focus related to the broken topic.
                graph = upsert_edge(
                    graph,
                    source_label=focus,
                    target_label=topic,
                    rel="related",
                    weight=0.7,
                    paper_id=paper_id,
                )
                graph = upsert_node(
                    graph,
                    label=focus,
                    understanding=0.25,
                    source="root_cause_wrong_mental_model",
                    paper_id=paper_id,
                )
            graph["needs_remediation"] = True

        elif cause == "shallow_pattern":
            if topic:
                graph = upsert_node(
                    graph,
                    label=topic,
                    understanding=0.25,
                    source="root_cause_shallow_pattern",
                    paper_id=paper_id,
                )
            graph["needs_remediation"] = True

        elif cause == "paper_gap" and paper_id:
            paper_gaps.append(paper_id)
            graph["needs_remediation"] = True

    for pid in dict.fromkeys(paper_gaps):
        graph = reseed_paper_nodes(graph, paper_id=pid, mental_model=mental_model)

    growth = list(graph.get("growth_areas") or [])
    for d in diagnoses:
        focus = str((d or {}).get("remediation_focus") or "").strip()
        if focus and focus not in growth:
            growth.insert(0, focus)
    graph["growth_areas"] = growth[:8]
    return recompute_paper_mastery(graph)


def reseed_paper_nodes(
    graph: dict[str, Any] | None,
    *,
    paper_id: str,
    mental_model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Re-seed concept nodes for a paper whose content never landed (paper_gap)."""
    graph = ensure_graph(graph)
    paper_id = str(paper_id).strip()
    pm = None
    for cand in (mental_model or {}).get("papers") or []:
        if str(cand.get("doc_id") or "") == paper_id:
            pm = cand
            break
    title = str((pm or {}).get("title") or paper_id)
    graph = upsert_node(
        graph,
        label=title,
        understanding=0.0,
        source="paper_gap_reseed",
        kind="paper",
        paper_id=paper_id,
    )
    labels: list[str] = []
    for c in (pm or {}).get("concepts") or []:
        label = str(c.get("label") or "").strip()
        if not label:
            continue
        graph = upsert_node(
            graph,
            label=label,
            understanding=0.0,
            source="paper_gap_reseed",
            kind=str(c.get("kind") or "concept"),
            paper_id=paper_id,
        )
        labels.append(label)
        graph = upsert_edge(
            graph,
            source_label=title,
            target_label=label,
            rel="related",
            weight=0.45,
            paper_id=paper_id,
        )
    if len(labels) >= 2:
        graph = seed_chain_edges(graph, labels, paper_id=paper_id)
    for e in (pm or {}).get("edges") or []:
        if not isinstance(e, dict):
            continue
        src = str(e.get("source") or "").strip()
        tgt = str(e.get("target") or "").strip()
        rel = str(e.get("rel") or "related")
        if src and tgt:
            graph = upsert_edge(
                graph,
                source_label=src,
                target_label=tgt,
                rel=rel if rel in EDGE_RELS else "related",
                weight=0.55,
                paper_id=paper_id,
            )
    return recompute_paper_mastery(graph)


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
    label_paper: dict[str, str | None] = {}
    for r in ratings:
        label = str(r.get("topic") or "").strip()
        if not label:
            continue
        paper_id = r.get("paper_id") or r.get("doc_id")
        paper_id = str(paper_id).strip() if paper_id else None
        graph = upsert_node(
            graph,
            label=label,
            understanding=float(r.get("understanding") or 0),
            source=source,
            paper_id=paper_id,
        )
        if label not in labels:
            labels.append(label)
            label_paper[label] = paper_id

    # Seed chains per paper when possible.
    by_paper: dict[str | None, list[str]] = {}
    for lab in labels:
        by_paper.setdefault(label_paper.get(lab), []).append(lab)
    for pid, labs in by_paper.items():
        if len(labs) >= 2:
            graph = seed_chain_edges(graph, labs, paper_id=pid)

    weak = [
        str(n.get("label"))
        for n in graph.get("nodes") or []
        if n.get("status") in {"gap", "learning"} and n.get("label")
    ] or labels[:3]

    growth_choices = [{"value": t, "description": f"Prioritize growth in {t}."} for t in weak[:6]]
    growth_choices.append(
        {"value": "balanced_review", "description": "No single weak area; review evenly."}
    )

    # Ask Decisions for edge types on up to 4 consecutive pairs (same paper preferred).
    pair_questions = []
    pairs: list[tuple[str, str, str | None]] = []
    for pid, labs in by_paper.items():
        for a, b in zip(labs, labs[1:]):
            pairs.append((a, b, pid))
            if len(pairs) >= 4:
                break
        if len(pairs) >= 4:
            break
    if not pairs and len(labels) >= 2:
        pairs = [(labels[i], labels[i + 1], label_paper.get(labels[i])) for i in range(min(4, len(labels) - 1))]

    for i, (a, b, _pid) in enumerate(pairs):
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
                "paper_id": n.get("paper_id"),
                "understanding": n.get("understanding"),
                "status": n.get("status"),
            }
            for n in graph.get("nodes") or []
        ],
        "existing_edges": graph.get("edges") or [],
        "ratings": [
            {
                "topic": r.get("topic"),
                "paper_id": r.get("paper_id") or r.get("doc_id"),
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

    for i, (a, b, pid) in enumerate(pairs):
        ans = by_name.get(f"edge_{i}") or {}
        rel = (
            str(ans.get("choice"))
            if ans.get("type") == "choice" and ans.get("choice") is not None
            else "related"
        )
        if rel == "none":
            sid, tid = node_id_for(a, paper_id=pid), node_id_for(b, paper_id=pid)
            graph["edges"] = [
                e
                for e in (graph.get("edges") or [])
                if not (e.get("source") == sid and e.get("target") == tid)
            ]
            continue
        if rel not in EDGE_RELS:
            rel = "related"
        weight = 0.85 if rel == "prereq" else (0.75 if rel == "mastery" else 0.55)
        graph = upsert_edge(
            graph, source_label=a, target_label=b, rel=rel, weight=weight, paper_id=pid
        )

    graph["growth_areas"] = [growth_area] if growth_area != "balanced_review" else weak[:3]
    graph["needs_remediation"] = needs_remediation
    graph["subject"] = subject
    graph = recompute_paper_mastery(graph)
    graph["updated_at"] = _utc_now()
    return graph


def public_graph(graph: dict[str, Any] | None) -> dict[str, Any]:
    g = ensure_graph(graph)
    return {
        "nodes": g.get("nodes") or [],
        "edges": g.get("edges") or [],
        "growth_areas": g.get("growth_areas") or [],
        "needs_remediation": bool(g.get("needs_remediation")),
        "paper_mastery": g.get("paper_mastery") or {},
        "subject": g.get("subject"),
        "updated_at": g.get("updated_at"),
    }
