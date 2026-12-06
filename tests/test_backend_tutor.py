"""Unit tests for adaptive tutor pipeline (mocked retrieve / Decisions / Chat)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from backend import tutor as tutor_svc


@pytest.fixture()
def tutor_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(tutor_svc, "SESSIONS_DIR", tmp_path / "tutor_sessions")
    return tmp_path


def _fake_hits() -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": "c1",
            "doc_id": "arxiv:1706.03762",
            "score": 0.9,
            "text": "Multi-head attention projects queries, keys, and values.",
        }
    ]


def _chat_diagnostic(**kwargs: Any) -> str:
    return json.dumps(
        {
            "questions": [
                {
                    "topic": "attention",
                    "prompt": "What is multi-head attention?",
                    "rubric": "Mentions parallel heads / QKV.",
                },
                {
                    "topic": "scaled-dot-product",
                    "prompt": "Why scale the dot product?",
                    "rubric": "Mentions large magnitudes / softmax.",
                },
                {
                    "topic": "positional",
                    "prompt": "What do positional encodings provide?",
                    "rubric": "Order / position information.",
                },
                {
                    "topic": "encoder",
                    "prompt": "What does an encoder layer contain?",
                    "rubric": "Attention + FFN + residuals.",
                },
                {
                    "topic": "decoder",
                    "prompt": "How does the decoder attend to the encoder?",
                    "rubric": "Cross-attention.",
                },
            ]
        }
    )


def _chat_chapter(**kwargs: Any) -> str:
    user = kwargs.get("user") or ""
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


def _chat_router(**kwargs: Any) -> str:
    user = kwargs.get("user") or ""
    system = (kwargs.get("system") or "").lower()
    if "Create exactly" in user or "diagnostic" in system:
        return _chat_diagnostic(**kwargs)
    if "past mistake" in system or "coach a learner" in system:
        return "Two chapters later: you skipped the causal chain — try working the trade-off explicitly."
    return _chat_chapter(**kwargs)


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
                    for c in choices:
                        if c.get("value") not in {"balanced_review"} and "attention" in str(
                            c.get("value")
                        ):
                            value = c["value"]
                            break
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


def test_scoring_instructions_reward_reasoning() -> None:
    qs = tutor_svc._answer_rating_questions()
    blob = json.dumps(qs).lower()
    assert "hit-and-trial" in blob or "reasoning" in blob
    assert "noob" in blob or "low-effort" in blob
    levels = qs[1]["levels"]
    assert levels[-1]["label"] == "strong"
    assert "trade-off" in levels[-1]["description"].lower() or "reasoning" in levels[-1][
        "description"
    ].lower()


def test_diagnostic_to_chapter_flow(tutor_tmp: Path) -> None:
    start = tutor_svc.start_diagnostic(
        subject="transformers",
        doc_id="arxiv:1706.03762",
        n_questions=5,
        retrieve_fn=lambda *a, **k: _fake_hits(),
        chat_fn=_chat_router,
    )
    assert start["phase"] == "diagnostic"
    assert start["done"] is False
    assert "rubric" not in start["question"]
    sid = start["session_id"]
    decide = _decision_factory(pass_all=True)

    for i in range(4):
        out = tutor_svc.answer_diagnostic(
            session_id=sid,
            answer=f"answer {i}",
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
    g = last["mind_map"]
    assert g and g.get("nodes")
    assert "edges" in g
    assert all("label" in n and "id" in n for n in g["nodes"])

    chapter = tutor_svc.get_chapter(
        session_id=sid,
        retrieve_fn=lambda *a, **k: _fake_hits(),
        chat_fn=_chat_router,
    )
    assert chapter["chapter_index"] == 1
    assert len(chapter["topics"]) == 5
    assert chapter["deferred_coaching"] == []  # diagnostic misses → ch 2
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
    assert result["explanation"] is None  # no immediate coaching
    assert result["next_chapter"] is not None

    snap = tutor_svc.get_session(sid)
    assert snap["phase"] == "complete"
    assert (tutor_tmp / "tutor_sessions" / f"{sid}.json").is_file()


def test_deferred_n_plus_2_coaching(tutor_tmp: Path) -> None:
    """Chapter-1 misses surface as coaching on chapter 3 (N+2)."""
    start = tutor_svc.start_diagnostic(
        subject="transformers",
        n_questions=5,
        retrieve_fn=lambda *a, **k: _fake_hits(),
        chat_fn=_chat_router,
    )
    sid = start["session_id"]
    fail = _decision_factory(pass_all=False, understanding=0.3)
    ok = _decision_factory(pass_all=True, understanding=2.5)

    # Fail all diagnostic → queued for chapter 2
    for i in range(5):
        tutor_svc.answer_diagnostic(
            session_id=sid, answer=f"idk {i}", decision_fn=fail
        )

    session = tutor_svc.load_session(sid)
    deferred = session["deferred_corrections"]
    assert deferred
    assert all(d["reveal_at_chapter"] == 2 for d in deferred)
    assert all(d["source_chapter"] == 0 for d in deferred)

    # Chapter 1: fail test → queue for chapter 3
    ch1 = tutor_svc.get_chapter(
        session_id=sid,
        retrieve_fn=lambda *a, **k: _fake_hits(),
        chat_fn=_chat_router,
    )
    assert ch1["chapter_index"] == 1
    # Diagnostic coaching not yet (due at 2)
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
    ch1_misses = [
        d for d in session["deferred_corrections"] if d["source_chapter"] == 1
    ]
    assert ch1_misses
    assert all(d["reveal_at_chapter"] == 3 for d in ch1_misses)

    # Advance to chapter 2 — diagnostic coaching appears
    adv = tutor_svc.advance_chapter(session_id=sid)
    assert adv["chapter_index"] == 2
    ch2 = tutor_svc.get_chapter(
        session_id=sid,
        retrieve_fn=lambda *a, **k: _fake_hits(),
        chat_fn=_chat_router,
    )
    assert ch2["chapter_index"] == 2
    assert len(ch2["deferred_coaching"]) >= 1
    assert all(c.get("coaching") for c in ch2["deferred_coaching"])

    tutor_svc.submit_test(
        session_id=sid,
        answers=[
            {"question_id": q["question_id"], "answer": "solid reasoning"}
            for q in ch2["test_questions"]
        ],
        decision_fn=ok,
        chat_fn=_chat_router,
    )

    # Advance to chapter 3 — chapter-1 coaching appears
    tutor_svc.advance_chapter(session_id=sid)
    ch3 = tutor_svc.get_chapter(
        session_id=sid,
        retrieve_fn=lambda *a, **k: _fake_hits(),
        chat_fn=_chat_router,
    )
    assert ch3["chapter_index"] == 3
    assert any(c.get("source_chapter") == 1 for c in ch3["deferred_coaching"])


def test_public_question_strips_hints() -> None:
    q = {
        "question_id": "diag-1",
        "topic": "attention",
        "prompt": "What is attention?",
        "rubric": "SECRET",
        "expected": "SECRET2",
    }
    pub = tutor_svc._public_question(q, index=0, total=5)
    assert pub["prompt"] == "What is attention?"
    assert "rubric" not in pub


def test_load_missing_session(tutor_tmp: Path) -> None:
    with pytest.raises(KeyError):
        tutor_svc.load_session("doesnotexist")
