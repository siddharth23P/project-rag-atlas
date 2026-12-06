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
    if "Topic " in user:
        # "Topic 1/5: attention"
        try:
            topic = user.split("Topic ", 1)[1].split(":", 1)[1].split("\n", 1)[0].strip()
        except IndexError:
            topic = "topic"
    return json.dumps(
        {
            "title": topic.title(),
            "content": f"Study notes for {topic}.",
            "test_prompt": f"Explain {topic}.",
            "rubric": f"Accurate {topic} explanation.",
        }
    )


def _chat_router(**kwargs: Any) -> str:
    user = kwargs.get("user") or ""
    if "Create exactly" in user or "diagnostic" in (kwargs.get("system") or "").lower():
        return _chat_diagnostic(**kwargs)
    if "post-test explanation" in user or "Results JSON" in user:
        return "You did well on attention; review decoder cross-attention next."
    return _chat_chapter(**kwargs)


def _decision_pass(*, input: Any, questions: list[dict[str, Any]]) -> dict[str, Any]:
    answers: list[dict[str, Any]] = []
    for q in questions:
        name = q.get("name")
        qtype = q.get("type")
        if qtype == "predicate":
            answers.append({"type": "predicate", "name": name, "probability": 0.82})
        elif qtype == "score":
            answers.append({"type": "score", "name": name, "score": 2.4, "confidence": 0.7})
        elif qtype == "choice":
            choices = q.get("choices") or []
            value = choices[0]["value"] if choices else "other"
            # Prefer a gap-like topic when present.
            for c in choices:
                if c.get("value") not in {"balanced_review"} and "attention" in str(c.get("value")):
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

    # Answer all but last
    for i in range(4):
        out = tutor_svc.answer_diagnostic(
            session_id=sid,
            answer=f"answer {i}",
            decision_fn=_decision_pass,
        )
        assert out["done"] is False
        assert out["question"] is not None
        assert "rubric" not in out["question"]

    last = tutor_svc.answer_diagnostic(
        session_id=sid,
        answer="final",
        decision_fn=_decision_pass,
    )
    assert last["done"] is True
    assert last["phase"] == "chapter_pending"
    assert last["mind_map"] is not None
    assert len(last["chapter_topics"]) == 5

    chapter = tutor_svc.get_chapter(
        session_id=sid,
        retrieve_fn=lambda *a, **k: _fake_hits(),
        chat_fn=_chat_router,
    )
    assert len(chapter["topics"]) == 5
    assert len(chapter["sections"]) == 5
    assert len(chapter["test_questions"]) == 5
    assert all("rubric" not in q for q in chapter["test_questions"])

    answers = [
        {"question_id": q["question_id"], "answer": f"ans-{q['question_id']}"}
        for q in chapter["test_questions"]
    ]
    result = tutor_svc.submit_test(
        session_id=sid,
        answers=answers,
        explain=True,
        decision_fn=_decision_pass,
        chat_fn=_chat_router,
    )
    assert result["total"] == 5
    assert result["passed_count"] == 5
    assert result["explanation"]
    assert result["next_chapter"] is not None
    assert len(result["next_chapter"]["topics"]) == 5

    plan = tutor_svc.get_next_chapter(sid)
    assert plan["next_chapter"]["focus"]
    mm = tutor_svc.get_mind_map(sid)
    assert mm["mind_map"]["nodes"]
    snap = tutor_svc.get_session(sid)
    assert snap["phase"] == "complete"
    assert snap["test_submitted"] is True

    # Session file persisted
    assert (tutor_tmp / "tutor_sessions" / f"{sid}.json").is_file()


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
    assert "expected" not in pub


def test_load_missing_session(tutor_tmp: Path) -> None:
    with pytest.raises(KeyError):
        tutor_svc.load_session("doesnotexist")
