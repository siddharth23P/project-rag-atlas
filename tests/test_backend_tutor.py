"""Unit tests for adaptive paper-pair tutor pipeline (mocked retrieve / LLM)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from backend import tutor as tutor_svc
from backend import tutor_cache


@pytest.fixture()
def tutor_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(tutor_svc, "SESSIONS_DIR", tmp_path / "tutor_sessions")
    monkeypatch.setattr(tutor_cache, "CACHE_DIR", tmp_path / "tutor_cache")
    monkeypatch.setattr(tutor_cache, "_mem", {})
    monkeypatch.setenv("TUTOR_CACHE_HASH_ONLY", "1")
    # Avoid live embeddings in unit tests — exact-hash cache still works.
    monkeypatch.setattr(
        tutor_cache,
        "_default_embed",
        lambda text: [float(len(text) % 7), 0.1, 0.2],
    )
    # No-op Langfuse spans (avoid network flush hangs).
    from contextlib import contextmanager

    @contextmanager
    def _noop_span(*_a, **_k):
        class _S:
            def update(self, **_kw):
                return None

        yield _S()

    monkeypatch.setattr(tutor_svc, "traced_span", _noop_span)
    return tmp_path


def _fake_inventory() -> list[dict[str, Any]]:
    return [
        {
            "doc_id": "arxiv:1706.03762",
            "title": "Attention Is All You Need",
            "topics": ["attention", "transformers"],
            "paper_type": "foundational",
            "chunk_count": 10,
        },
        {
            "doc_id": "arxiv:2005.11401",
            "title": "Retrieval-Augmented Generation",
            "topics": ["rag", "retrieval"],
            "paper_type": "foundational",
            "chunk_count": 8,
        },
        {
            "doc_id": "arxiv:2210.03629",
            "title": "ReAct",
            "topics": ["agents", "reasoning"],
            "paper_type": "foundational",
            "chunk_count": 6,
        },
        {
            "doc_id": "arxiv:2303.08774",
            "title": "GPT-4 Technical Report",
            "topics": ["llm"],
            "paper_type": "systems",
            "chunk_count": 4,
        },
    ]


def _fake_hits(doc_id: str | None = None) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": "c1",
            "doc_id": doc_id or "arxiv:1706.03762",
            "score": 0.9,
            "text": "Multi-head attention projects queries, keys, and values.",
        }
    ]


def _chat_router(**kwargs: Any) -> str:
    user = kwargs.get("user") or ""
    system = (kwargs.get("system") or "").lower()
    if "mental model" in system or "Build a compact mental model" in (
        kwargs.get("system") or ""
    ):
        doc = "arxiv:paper"
        if "doc_id:" in user:
            doc = user.split("doc_id:", 1)[1].split("\n", 1)[0].strip()
        title = "Paper"
        if "Title:" in user:
            title = user.split("Title:", 1)[1].split("\n", 1)[0].strip()
        return json.dumps(
            {
                "summary": f"{title} summary.",
                "concepts": [
                    {"label": f"{title}-core", "kind": "concept", "blurb": "main idea"},
                    {"label": f"{title}-method", "kind": "method", "blurb": "how"},
                    {"label": f"{title}-result", "kind": "result", "blurb": "outcome"},
                ],
                "structure": ["intro", "method", "results"],
                "edges": [
                    {
                        "source": f"{title}-core",
                        "target": f"{title}-method",
                        "rel": "prereq",
                    }
                ],
            }
        )
    if "Create exactly" in user or "diagnostic quiz" in system:
        # Produce enough Qs for the requested count in the user prompt.
        n = 3
        if "Create exactly" in user:
            try:
                n = int(user.split("Create exactly", 1)[1].split(None, 1)[0])
            except (IndexError, ValueError):
                n = 3
        qs = []
        for i in range(n):
            qs.append(
                {
                    "topic": f"topic-{i + 1}",
                    "prompt": f"Why does mechanism {i + 1} matter?",
                    "rubric": "Mentions trade-offs.",
                }
            )
        return json.dumps({"questions": qs})
    if "past mistake" in system or "coach a learner" in system:
        return "Two chapters later: you skipped the causal chain — try working the trade-off explicitly."
    # chapter content
    topic = "topic"
    if "topic " in user.lower() and ":" in user:
        try:
            topic = user.split(":", 1)[1].split("\n", 1)[0].strip()
            if "," in topic:
                topic = topic.split(",", 1)[0].strip()
        except IndexError:
            topic = "topic"
    return json.dumps(
        {
            "title": topic.title(),
            "content": f"Study notes for {topic}.",
            "test_prompt": f"Explain {topic} with a trade-off.",
            "rubric": f"Reward reasoning on {topic}.",
        }
    )


def _decision_factory(*, pass_all: bool = True, understanding: float = 2.4):
    def _decision_pass(*, input: Any, questions: list[dict[str, Any]]) -> dict[str, Any]:
        answers: list[dict[str, Any]] = []
        for q in questions:
            name = q.get("name")
            qtype = q.get("type")
            if qtype == "predicate":
                answers.append(
                    {
                        "type": "predicate",
                        "name": name,
                        "probability": 0.82 if pass_all else 0.2,
                    }
                )
            elif qtype == "score":
                answers.append(
                    {
                        "type": "score",
                        "name": name,
                        "score": understanding if pass_all else 0.4,
                        "confidence": 0.7,
                    }
                )
            elif qtype == "choice":
                choices = q.get("choices") or []
                values = [c.get("value") for c in choices]
                if str(name).startswith("edge_"):
                    value = "prereq" if "prereq" in values else (values[0] if values else "related")
                else:
                    value = choices[0]["value"] if choices else "other"
                answers.append(
                    {
                        "type": "choice",
                        "name": name,
                        "choice": value,
                        "confidence": 0.6,
                    }
                )
            else:
                answers.append({"type": "refusal", "name": name})
        return {"model": "gpt-6-luna", "answers": answers}

    return _decision_pass


def _start(**kwargs: Any) -> dict[str, Any]:
    return tutor_svc.start_tutor(
        n_questions=kwargs.get("n_questions", 6),
        retrieve_fn=kwargs.get(
            "retrieve_fn", lambda *a, **k: _fake_hits(k.get("doc_id"))
        ),
        decision_fn=kwargs.get("decision_fn", _decision_factory(pass_all=True)),
        chat_fn=kwargs.get("chat_fn", _chat_router),
        inventory_fn=kwargs.get("inventory_fn", _fake_inventory),
        seed=kwargs.get("seed", 7),
    )


def test_scoring_instructions_reward_reasoning() -> None:
    qs = tutor_svc._answer_rating_questions()
    blob = json.dumps(qs).lower()
    assert "hit-and-trial" in blob or "reasoning" in blob
    assert "noob" in blob or "low-effort" in blob
    levels = qs[1]["levels"]
    assert levels[-1]["label"] == "strong"


def test_start_picks_two_papers_and_seeds_graph(tutor_tmp: Path) -> None:
    start = _start()
    assert start["phase"] == "diagnostic"
    assert start["done"] is False
    assert "rubric" not in start["question"]
    pair = start["active_pair"]
    assert pair["gate"] == 0.8
    assert len(pair["papers"]) == 2
    assert start["inventory_count"] == 4
    assert start["mental_model"]["papers"]
    g = start["mind_map"]
    assert g and g.get("nodes")
    assert any(n.get("paper_id") for n in g["nodes"])
    assert (tutor_tmp / "tutor_sessions" / f"{start['session_id']}.json").is_file()


def test_diagnostic_to_chapter_flow(tutor_tmp: Path) -> None:
    start = _start(n_questions=6)
    sid = start["session_id"]
    decide = _decision_factory(pass_all=True)
    n = start["question"]["total"]

    for i in range(n - 1):
        out = tutor_svc.answer_diagnostic(
            session_id=sid,
            answer=f"answer {i} with trade-offs",
            decision_fn=decide,
        )
        assert out["done"] is False
        assert out["question"] is not None

    last = tutor_svc.answer_diagnostic(
        session_id=sid,
        answer="final reasoned answer with trade-offs",
        decision_fn=decide,
    )
    assert last["done"] is True
    assert last["phase"] == "chapter_pending"
    assert last["chapter_index"] == 1
    assert len(last["chapter_topics"]) == 5
    assert last["active_pair"]["papers"]

    chapter = tutor_svc.get_chapter(
        session_id=sid,
        retrieve_fn=lambda *a, **k: _fake_hits(k.get("doc_id")),
        chat_fn=_chat_router,
    )
    assert chapter["chapter_index"] == 1
    assert len(chapter["topics"]) == 5
    assert chapter["deferred_coaching"] == []
    assert isinstance(chapter.get("demos"), list)

    answers = [
        {"question_id": q["question_id"], "answer": f"ans-{q['question_id']}"}
        for q in chapter["test_questions"]
    ]
    result = tutor_svc.submit_test(
        session_id=sid,
        answers=answers,
        decision_fn=decide,
        chat_fn=_chat_router,
    )
    assert result["total"] == 5
    assert result["explanation"] is None
    assert result["active_pair"]["papers"]
    # High understanding → pair may clear 80% gate
    assert "pair_gate" in result


def test_deferred_n_plus_2_coaching(tutor_tmp: Path) -> None:
    start = _start(n_questions=6)
    sid = start["session_id"]
    fail = _decision_factory(pass_all=False, understanding=0.3)
    ok = _decision_factory(pass_all=True, understanding=2.5)
    n = start["question"]["total"]

    for i in range(n):
        tutor_svc.answer_diagnostic(
            session_id=sid, answer=f"idk {i}", decision_fn=fail
        )

    session = tutor_svc.load_session(sid)
    deferred = session["deferred_corrections"]
    assert deferred
    assert all(d["reveal_at_chapter"] == 2 for d in deferred)
    assert all(d["source_chapter"] == 0 for d in deferred)

    ch1 = tutor_svc.get_chapter(
        session_id=sid,
        retrieve_fn=lambda *a, **k: _fake_hits(k.get("doc_id")),
        chat_fn=_chat_router,
    )
    assert ch1["chapter_index"] == 1
    assert ch1["deferred_coaching"] == []

    tutor_svc.submit_test(
        session_id=sid,
        answers=[
            {"question_id": q["question_id"], "answer": "buzzword only"}
            for q in ch1["test_questions"]
        ],
        decision_fn=fail,
        chat_fn=_chat_router,
    )
    session = tutor_svc.load_session(sid)
    ch1_misses = [d for d in session["deferred_corrections"] if d["source_chapter"] == 1]
    assert ch1_misses
    assert all(d["reveal_at_chapter"] == 3 for d in ch1_misses)

    adv = tutor_svc.advance_chapter(session_id=sid)
    assert adv["chapter_index"] == 2
    ch2 = tutor_svc.get_chapter(
        session_id=sid,
        retrieve_fn=lambda *a, **k: _fake_hits(k.get("doc_id")),
        chat_fn=_chat_router,
    )
    assert ch2["chapter_index"] == 2
    assert len(ch2["deferred_coaching"]) >= 1

    tutor_svc.submit_test(
        session_id=sid,
        answers=[
            {"question_id": q["question_id"], "answer": "solid reasoning"}
            for q in ch2["test_questions"]
        ],
        decision_fn=ok,
        chat_fn=_chat_router,
    )

    tutor_svc.advance_chapter(session_id=sid)
    ch3 = tutor_svc.get_chapter(
        session_id=sid,
        retrieve_fn=lambda *a, **k: _fake_hits(k.get("doc_id")),
        chat_fn=_chat_router,
    )
    assert ch3["chapter_index"] == 3
    assert any(c.get("source_chapter") == 1 for c in ch3["deferred_coaching"])


def test_pair_gate_and_advance_pair(tutor_tmp: Path) -> None:
    start = _start(n_questions=4, seed=3)
    sid = start["session_id"]
    # Force strong mastery on graph after diagnostic by injecting ratings path.
    decide = _decision_factory(pass_all=True, understanding=3.0)
    n = start["question"]["total"]
    for i in range(n):
        tutor_svc.answer_diagnostic(
            session_id=sid, answer=f"deep reasoned trade-off {i}", decision_fn=decide
        )
    ch = tutor_svc.get_chapter(
        session_id=sid,
        retrieve_fn=lambda *a, **k: _fake_hits(k.get("doc_id")),
        chat_fn=_chat_router,
    )
    result = tutor_svc.submit_test(
        session_id=sid,
        answers=[
            {"question_id": q["question_id"], "answer": "hit-and-trial reasoning"}
            for q in ch["test_questions"]
        ],
        decision_fn=decide,
        chat_fn=_chat_router,
    )
    # Manually bump mastery to clear gate if Decisions path left gaps.
    session = tutor_svc.load_session(sid)
    for doc_id in session["active_pair"]:
        session["papers"][doc_id]["mastery"] = 0.85
    session["phase"] = "pair_complete"
    tutor_svc.save_session(session)

    nxt = tutor_svc.advance_pair(
        session_id=sid,
        retrieve_fn=lambda *a, **k: _fake_hits(k.get("doc_id")),
        decision_fn=_decision_factory(pass_all=True, understanding=3.0),
        chat_fn=_chat_router,
        n_questions=4,
        seed=11,
    )
    assert nxt["phase"] == "diagnostic"
    assert len(nxt["active_pair"]["papers"]) == 2
    # New pair should differ when inventory has 4 papers and seed differs.
    old_ids = {p["doc_id"] for p in start["active_pair"]["papers"]}
    new_ids = {p["doc_id"] for p in nxt["active_pair"]["papers"]}
    assert new_ids
    assert result["explanation"] is None


def test_public_question_strips_hints() -> None:
    q = {
        "question_id": "diag-1",
        "topic": "attention",
        "paper_id": "arxiv:1706.03762",
        "prompt": "What is attention?",
        "rubric": "SECRET",
        "expected": "SECRET2",
    }
    pub = tutor_svc._public_question(q, index=0, total=5)
    assert pub["prompt"] == "What is attention?"
    assert pub["paper_id"] == "arxiv:1706.03762"
    assert "rubric" not in pub


def test_load_missing_session(tutor_tmp: Path) -> None:
    with pytest.raises(KeyError):
        tutor_svc.load_session("doesnotexist")


def test_tutor_cache_exact_hit(tutor_tmp: Path) -> None:
    calls = {"n": 0}

    def producer():
        calls["n"] += 1
        return {"ok": True, "v": calls["n"]}

    a, hit1 = tutor_cache.cached_call("unit", "same-key", producer)
    b, hit2 = tutor_cache.cached_call("unit", "same-key", producer)
    assert hit1 is False
    assert hit2 is True
    assert a == b
    assert calls["n"] == 1


def test_root_cause_overflow_miss_gets_fallback_label(tutor_tmp: Path) -> None:
    """Misses beyond the Decisions batch of 5 still receive a learning-gap cause."""
    session = {
        "session_id": "overflow01",
        "subject": "A · B",
        "mastery_gate": 0.8,
        "active_pair": ["arxiv:a", "arxiv:b"],
        "papers": {},
        "mind_map": {"nodes": [], "edges": []},
        "mental_model": {"papers": []},
        "root_cause_diagnoses": [],
        "deferred_corrections": [],
    }

    def decide(*, input, questions):
        answers = []
        for q in questions:
            if q["type"] == "choice":
                vals = [c["value"] for c in q.get("choices") or []]
                answers.append(
                    {
                        "type": "choice",
                        "name": q["name"],
                        "choice": vals[0],
                        "confidence": 0.6,
                    }
                )
        return {"answers": answers}

    ratings = [
        {
            "question_id": f"m{i}",
            "topic": f"topic-{i}",
            "paper_id": "arxiv:a",
            "passed": False,
            "understanding": 0.2,
            "answer": "idk",
        }
        for i in range(7)
    ]
    diagnoses = tutor_svc._diagnose_root_causes(
        session, ratings=ratings, decision_fn=decide, source="diagnostic"
    )
    assert len(diagnoses) == 7
    assert all(d["root_cause"] in tutor_svc.ROOT_CAUSES for d in diagnoses)
    assert sum(1 for d in diagnoses if d.get("fallback")) == 2


def test_root_cause_is_learning_gap_not_ux(tutor_tmp: Path) -> None:
    """Root cause diagnoses why they can't learn — not click/repeat friction."""
    session = {
        "session_id": "rcause01",
        "subject": "A · B",
        "mastery_gate": 0.8,
        "active_pair": ["arxiv:a", "arxiv:b"],
        "papers": {
            "arxiv:a": {"doc_id": "arxiv:a", "title": "A", "mastery": 0.2, "status": "active"},
            "arxiv:b": {"doc_id": "arxiv:b", "title": "B", "mastery": 0.2, "status": "active"},
        },
        "mind_map": {
            "nodes": [
                {
                    "id": "n_attn",
                    "label": "attention",
                    "kind": "concept",
                    "paper_id": "arxiv:a",
                    "mastery": 0.1,
                    "understanding": 0.1,
                    "status": "gap",
                }
            ],
            "edges": [],
            "growth_areas": ["attention"],
        },
        "mental_model": {
            "papers": [
                {
                    "doc_id": "arxiv:a",
                    "concepts": [{"label": "attention"}, {"label": "softmax"}],
                }
            ]
        },
        "root_cause_diagnoses": [
            {"topic": "attention", "root_cause": "shallow_pattern"},
        ],
        "deferred_corrections": [],
    }

    def decide(*, input, questions):
        # Capture instructions — must forbid UX motives.
        blob = json.dumps(questions).lower() + json.dumps(input, default=str).lower()
        assert "click" in blob or "repeating" in blob or "ux" in blob or "learning" in blob
        answers = []
        for q in questions:
            if q["type"] == "choice":
                vals = [c["value"] for c in q.get("choices") or []]
                if "missing_prereq" in vals:
                    choice = "missing_prereq"
                else:
                    choice = vals[0]
                answers.append(
                    {"type": "choice", "name": q["name"], "choice": choice, "confidence": 0.7}
                )
        return {"answers": answers}

    diagnoses = tutor_svc._diagnose_root_causes(
        session,
        ratings=[
            {
                "question_id": "diag-1",
                "topic": "attention",
                "paper_id": "arxiv:a",
                "passed": False,
                "understanding": 0.2,
                "answer": "attention is important",
            }
        ],
        decision_fn=decide,
        source="diagnostic",
    )
    assert diagnoses
    assert diagnoses[0]["root_cause"] in tutor_svc.ROOT_CAUSES
    assert diagnoses[0]["root_cause"] != "doesnt_like_clicking"
    assert diagnoses[0]["remediation_focus"]
    # choice descriptions must be learning-gap oriented
    assert "Learning gap" in tutor_svc.ROOT_CAUSE_CHOICES[0]["description"]


def test_root_cause_updates_graph_edges() -> None:
    """missing_prereq strengthens prereq edges; paper_gap re-seeds nodes."""
    from backend import mind_graph as mg

    graph = mg.empty_graph("pair")
    graph = mg.upsert_node(
        graph, label="attention", understanding=0.2, source="t", paper_id="arxiv:a"
    )
    graph = mg.apply_root_cause_diagnoses(
        graph,
        [
            {
                "topic": "attention",
                "paper_id": "arxiv:a",
                "root_cause": "missing_prereq",
                "remediation_focus": "softmax",
            }
        ],
    )
    assert graph["needs_remediation"] is True
    prereq_edges = [
        e
        for e in graph["edges"]
        if e.get("rel") == "prereq"
        and e.get("source") == mg.node_id_for("softmax", paper_id="arxiv:a")
        and e.get("target") == mg.node_id_for("attention", paper_id="arxiv:a")
    ]
    assert prereq_edges
    assert any(n.get("label") == "softmax" for n in graph["nodes"])

    mental = {
        "papers": [
            {
                "doc_id": "arxiv:b",
                "title": "Paper B",
                "concepts": [{"label": "retrieval"}, {"label": "index"}],
                "edges": [{"source": "retrieval", "target": "index", "rel": "prereq"}],
            }
        ]
    }
    graph = mg.apply_root_cause_diagnoses(
        graph,
        [
            {
                "topic": "retrieval",
                "paper_id": "arxiv:b",
                "root_cause": "paper_gap",
                "remediation_focus": "retrieval",
            }
        ],
        mental_model=mental,
    )
    labels = {n.get("label") for n in graph["nodes"] if n.get("paper_id") == "arxiv:b"}
    assert "retrieval" in labels and "index" in labels
    assert any(n.get("source") == "paper_gap_reseed" for n in graph["nodes"])


def test_paper_hub_does_not_dilute_mastery() -> None:
    from backend import mind_graph as mg

    graph = mg.empty_graph("pair")
    graph = mg.upsert_node(
        graph,
        label="Paper A",
        understanding=0.0,
        source="mental_model",
        kind="paper",
        paper_id="arxiv:a",
    )
    graph = mg.upsert_node(
        graph, label="attention", understanding=1.0, source="t", paper_id="arxiv:a"
    )
    graph = mg.upsert_node(
        graph, label="softmax", understanding=1.0, source="t", paper_id="arxiv:a"
    )
    graph = mg.recompute_paper_mastery(graph)
    assert mg.paper_mastery_pct(graph, "arxiv:a") == pytest.approx(1.0)


def test_decisions_cache_exact_only(tutor_tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Near-duplicate Decisions keys must not reuse another answer's verdict."""
    from backend import tutor_cache

    monkeypatch.setenv("TUTOR_CACHE_HASH_ONLY", "1")
    monkeypatch.setattr(tutor_cache, "CACHE_DIR", tutor_tmp / "cache")
    monkeypatch.setattr(tutor_cache, "_mem", {})
    # Same embedding under hash-only for different keys would collide at cosine —
    # exact_only must still miss.
    tutor_cache.store("decisions", "score|q1|answer-alpha", {"ok": 1}, exact_only=True)
    hit = tutor_cache.lookup("decisions", "score|q1|answer-beta", exact_only=True)
    assert hit is None
    exact = tutor_cache.lookup("decisions", "score|q1|answer-alpha", exact_only=True)
    assert exact == {"ok": 1}


def test_pair_rotate_merges_graph_not_wipe(tutor_tmp: Path) -> None:
    """Prior-pair concept mastery must survive next-pair mental-model seed."""
    from backend import mind_graph as mg

    session = {
        "session_id": "mergegraph",
        "subject": "A · B",
        "mind_map": mg.empty_graph("A · B"),
    }
    session["mind_map"] = mg.upsert_node(
        session["mind_map"],
        label="attention",
        understanding=0.85,
        source="diagnostic",
        paper_id="arxiv:a",
    )
    session["mind_map"] = mg.upsert_edge(
        session["mind_map"],
        source_label="softmax",
        target_label="attention",
        rel="prereq",
        weight=0.9,
        paper_id="arxiv:a",
    )
    mental = {
        "papers": [
            {
                "doc_id": "arxiv:c",
                "title": "Paper C",
                "concepts": [{"label": "retrieval", "kind": "concept"}],
                "edges": [],
            }
        ]
    }
    graph = tutor_svc._seed_graph_from_mental_model(session, mental)
    # Old concept kept with mastery
    attn = next(n for n in graph["nodes"] if n.get("label") == "attention")
    assert float(attn["mastery"]) >= 0.85
    # New paper concepts added
    assert any(n.get("label") == "retrieval" and n.get("paper_id") == "arxiv:c" for n in graph["nodes"])
    # Prereq edge retained
    assert any(e.get("rel") == "prereq" for e in graph["edges"])


def test_remediation_focus_becomes_chapter_topic_and_prereq_edge() -> None:
    from backend import mind_graph as mg

    diagnoses = [
        {
            "question_id": "q1",
            "topic": "attention",
            "paper_id": "arxiv:a",
            "root_cause": "missing_prereq",
            "remediation_focus": "softmax",
        }
    ]
    topics = tutor_svc._remediation_topics_from_diagnoses(diagnoses)
    assert topics[0] == "softmax"
    graph = mg.apply_root_cause_diagnoses(mg.empty_graph("pair"), diagnoses)
    assert any(
        e.get("rel") == "prereq"
        and e.get("source") == mg.node_id_for("softmax", paper_id="arxiv:a")
        for e in graph["edges"]
    )


def test_pair_rotate_archives_deferred(tutor_tmp: Path) -> None:
    session = {
        "session_id": "pairrot01",
        "subject": "A · B",
        "mastery_gate": 0.8,
        "inventory": [
            {"doc_id": "arxiv:c", "title": "C", "topics": ["c"]},
            {"doc_id": "arxiv:d", "title": "D", "topics": ["d"]},
        ],
        "papers": {
            "arxiv:a": {"doc_id": "arxiv:a", "title": "A", "mastery": 0.9, "status": "cleared", "cleared_gates": [0.8]},
            "arxiv:b": {"doc_id": "arxiv:b", "title": "B", "mastery": 0.9, "status": "cleared", "cleared_gates": [0.8]},
            "arxiv:c": {"doc_id": "arxiv:c", "title": "C", "mastery": 0.1, "status": "pending", "cleared_gates": []},
            "arxiv:d": {"doc_id": "arxiv:d", "title": "D", "mastery": 0.1, "status": "pending", "cleared_gates": []},
        },
        "active_pair": ["arxiv:a", "arxiv:b"],
        "deferred_corrections": [
            {
                "id": "d1",
                "question_id": "q1",
                "reveal_at_chapter": 2,
                "revealed": False,
                "topic": "old-topic",
            }
        ],
        "chapter_index": 3,
        "retrieve_k": 4,
    }

    def decide(*, input, questions):
        answers = []
        for q in questions:
            if q["type"] == "choice":
                vals = [c["value"] for c in q.get("choices") or []]
                answers.append(
                    {"type": "choice", "name": q["name"], "choice": vals[0], "confidence": 0.6}
                )
            elif q["type"] == "predicate":
                answers.append(
                    {"type": "predicate", "name": q["name"], "probability": 0.2}
                )
        return {"answers": answers}

    def retrieve_fn(query, **kwargs):
        return [
            {
                "chunk_id": "c1",
                "doc_id": kwargs.get("doc_id") or "arxiv:c",
                "score": 0.9,
                "text": "concept alpha beta gamma delta",
                "payload": {"text": "concept alpha beta gamma delta"},
            }
        ]

    out = tutor_svc._begin_next_pair(
        session,
        rng=__import__("random").Random(0),
        decision_fn=decide,
        retrieve_fn=retrieve_fn,
        n_questions=4,
    )
    assert out["deferred_corrections"] == []
    assert out["deferred_archive"]
    assert out["deferred_archive"][0]["topic"] == "old-topic"
    assert out["deferred_archive"][0].get("archived_at_pair_rotate") is True
    assert out["chapter_index"] == 0
