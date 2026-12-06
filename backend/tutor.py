"""Adaptive RAG learning tutor: diagnostic → mind map → 5-topic chapter → test.

Model split (prefs):
- Decisions API (``gpt-6-luna`` only): scoring, pass/fail, growth areas,
  topic/chapter choice, mind-node updates, next-chapter plan.
- Chat (``gpt-4.1-mini``): diagnostic Qs, chapter content, post-test explanation.
- Embeddings + ``rag.retrieve``: grounding over ``research_chunks_v1``.

Sessions persist as JSON under ``data/tutor_sessions/``.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
from openai import OpenAI

from rag.config.paths import DATA_DIR
from rag.config.settings import get_settings
from rag.observability.langfuse_tracing import traced_span
from rag.retrieve import retrieve

DECISIONS_MODEL = "gpt-6-luna"
DECISIONS_URL = "https://api.openai.com/v1/decisions"
DEFAULT_DIAGNOSTIC_N = 5
CHAPTER_TOPIC_COUNT = 5
SESSIONS_DIR = DATA_DIR / "tutor_sessions"

RetrieveFn = Callable[..., list[dict[str, Any]]]
DecisionFn = Callable[..., dict[str, Any]]
ChatFn = Callable[..., str]

UNDERSTANDING_LEVELS = [
    {
        "label": "none",
        "description": "Answer is wrong, empty, or unrelated to the question.",
    },
    {
        "label": "partial",
        "description": "Some relevant points but missing key ideas or incorrect details.",
    },
    {
        "label": "solid",
        "description": "Mostly correct with the main ideas present.",
    },
    {
        "label": "strong",
        "description": "Accurate, complete, and shows clear understanding.",
    },
]


# --- store -------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sessions_dir() -> Path:
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    return SESSIONS_DIR


def session_path(session_id: str) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "", session_id)
    if not safe or safe != session_id:
        raise ValueError("invalid session_id")
    return sessions_dir() / f"{safe}.json"


def save_session(session: dict[str, Any]) -> None:
    session["updated_at"] = _utc_now()
    path = session_path(str(session["session_id"]))
    path.write_text(json.dumps(session, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_session(session_id: str) -> dict[str, Any]:
    path = session_path(session_id)
    if not path.is_file():
        raise KeyError(f"session not found: {session_id}")
    return json.loads(path.read_text(encoding="utf-8"))


# --- LLM helpers -------------------------------------------------------------


def create_decision(
    *,
    input: str | list[dict[str, Any]],
    questions: list[dict[str, Any]],
    api_key: str | None = None,
) -> dict[str, Any]:
    """POST /v1/decisions with model gpt-6-luna only."""
    settings = get_settings()
    key = (api_key or settings.openai_api_key or "").strip()
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    payload = {"model": DECISIONS_MODEL, "input": input, "questions": questions}
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(
            DECISIONS_URL,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        resp.raise_for_status()
        return resp.json()


def chat_complete(
    *,
    system: str,
    user: str,
    api_key: str | None = None,
    model: str | None = None,
    temperature: float = 0.2,
) -> str:
    settings = get_settings()
    key = (api_key or settings.openai_api_key or "").strip()
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    use_model = model or settings.openai_chat_model
    client = OpenAI(api_key=key)
    resp = client.chat.completions.create(
        model=use_model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return (resp.choices[0].message.content or "").strip()


def _answers_by_name(decision: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for ans in decision.get("answers") or []:
        if isinstance(ans, dict) and ans.get("name"):
            out[str(ans["name"])] = ans
    return out


def _hit_text(hit: dict[str, Any]) -> str:
    payload = hit.get("payload") if isinstance(hit.get("payload"), dict) else {}
    for candidate in (
        payload.get("text") if payload else None,
        hit.get("text"),
        hit.get("text_preview"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return ""


def _extract_json(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def _contexts_blob(hits: list[dict[str, Any]], *, max_chars: int = 10_000) -> str:
    parts = [_hit_text(h) for h in hits if _hit_text(h)]
    blob = "\n\n---\n\n".join(parts)
    if len(blob) > max_chars:
        return blob[:max_chars] + "\n\n[context truncated]"
    return blob


def _public_question(q: dict[str, Any], *, index: int, total: int) -> dict[str, Any]:
    """Strip rubrics / expected answers — never leak hints during Q&A."""
    return {
        "index": index,
        "total": total,
        "question_id": q.get("question_id"),
        "topic": q.get("topic"),
        "prompt": q.get("prompt"),
    }


# --- pipeline steps ----------------------------------------------------------


def start_diagnostic(
    *,
    subject: str,
    doc_id: str | None = None,
    topics: list[str] | None = None,
    k: int = 8,
    n_questions: int = DEFAULT_DIAGNOSTIC_N,
    retrieve_fn: RetrieveFn | None = None,
    chat_fn: ChatFn | None = None,
) -> dict[str, Any]:
    """Retrieve → generate diagnostic questions (Chat). No Decisions yet."""
    settings = get_settings()
    n_questions = max(1, min(int(n_questions), 10))
    subject = subject.strip()
    if not subject:
        raise ValueError("subject is required")

    retrieve_impl = retrieve_fn or retrieve
    chat_impl = chat_fn or (
        lambda **kw: chat_complete(system=kw["system"], user=kw["user"])
    )

    with traced_span(
        "tutor.diagnostic.start",
        trace_name="tutor-diagnostic",
        metadata={"subject": subject, "doc_id": doc_id, "k": k},
        tags=["tutor", "diagnostic"],
        input={"subject": subject, "n_questions": n_questions},
    ) as span:
        hits = retrieve_impl(
            f"key concepts and fundamentals of {subject}",
            k=k,
            doc_id=doc_id,
            topics=topics,
        )
        contexts = _contexts_blob(hits)
        system = (
            "You write diagnostic quiz questions for a RAG learning tutor. "
            "Return ONLY valid JSON. Never include hints, answer keys, or "
            "explanations in the question prompt shown to the learner."
        )
        user = (
            f"Subject: {subject}\n"
            f"Create exactly {n_questions} open-ended diagnostic questions "
            "grounded ONLY in the context excerpts.\n"
            "JSON schema:\n"
            '{"questions":[{"topic":"short topic label","prompt":"question text",'
            '"rubric":"grading notes for the teacher only"}]}\n\n'
            f"Context excerpts:\n{contexts or '(no retrieval hits — use general subject knowledge sparingly)'}"
        )
        raw = chat_impl(system=system, user=user)
        try:
            parsed = _extract_json(raw)
            qlist = list(parsed.get("questions") or [])
        except (json.JSONDecodeError, AttributeError, TypeError) as exc:
            raise RuntimeError(f"failed to parse diagnostic questions: {exc}") from exc

        questions: list[dict[str, Any]] = []
        for i, item in enumerate(qlist[:n_questions]):
            if not isinstance(item, dict):
                continue
            prompt = str(item.get("prompt") or "").strip()
            if not prompt:
                continue
            questions.append(
                {
                    "question_id": f"diag-{i + 1}",
                    "topic": str(item.get("topic") or f"topic-{i + 1}").strip(),
                    "prompt": prompt,
                    "rubric": str(item.get("rubric") or "").strip(),
                }
            )
        if len(questions) < n_questions:
            # Pad with generic prompts if the model under-delivered.
            while len(questions) < n_questions:
                i = len(questions) + 1
                questions.append(
                    {
                        "question_id": f"diag-{i}",
                        "topic": f"{subject}-core-{i}",
                        "prompt": f"In your own words, explain one core idea about {subject} (item {i}).",
                        "rubric": "Look for accurate, specific concepts.",
                    }
                )

        session_id = uuid.uuid4().hex
        session: dict[str, Any] = {
            "session_id": session_id,
            "subject": subject,
            "doc_id": doc_id,
            "topics": list(topics or []),
            "phase": "diagnostic",
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "retrieve_k": k,
            "chunk_ids": [h.get("chunk_id") for h in hits],
            "diagnostic": {
                "questions": questions,
                "cursor": 0,
                "ratings": [],
            },
            "mind_map": {"nodes": [], "growth_areas": []},
            "chapter": None,
            "test": None,
            "next_chapter": None,
            "models": {
                "chat": settings.openai_chat_model,
                "decisions": DECISIONS_MODEL,
                "embed": settings.openai_embedding_model,
            },
        }
        save_session(session)
        span.update(
            output={
                "session_id": session_id,
                "n_questions": len(questions),
                "hit_count": len(hits),
            }
        )

    first = questions[0]
    return {
        "session_id": session_id,
        "phase": "diagnostic",
        "subject": subject,
        "question": _public_question(first, index=0, total=len(questions)),
        "done": False,
    }


def answer_diagnostic(
    *,
    session_id: str,
    answer: str,
    decision_fn: DecisionFn | None = None,
) -> dict[str, Any]:
    """Score one diagnostic answer via Decisions; advance or finish → mind map."""
    session = load_session(session_id)
    if session.get("phase") != "diagnostic":
        raise ValueError(f"session phase is {session.get('phase')}, expected diagnostic")

    diag = session["diagnostic"]
    cursor = int(diag["cursor"])
    questions = list(diag["questions"])
    if cursor >= len(questions):
        raise ValueError("diagnostic already complete")

    q = questions[cursor]
    answer_text = (answer or "").strip()
    decide = decision_fn or create_decision

    with traced_span(
        "tutor.diagnostic.answer",
        trace_name="tutor-diagnostic-answer",
        metadata={"session_id": session_id, "question_id": q["question_id"]},
        tags=["tutor", "decisions"],
        input={"question_id": q["question_id"]},
    ) as span:
        evidence = (
            f"Subject: {session['subject']}\n"
            f"Topic: {q.get('topic')}\n"
            f"Question: {q.get('prompt')}\n"
            f"Teacher rubric: {q.get('rubric') or 'n/a'}\n"
            f"Learner answer: {answer_text or '(empty)'}"
        )
        decision = decide(
            input=evidence,
            questions=[
                {
                    "type": "predicate",
                    "name": "answer_correct",
                    "instructions": (
                        "Does the learner answer correctly address the question "
                        "with accurate substance (allowing minor wording differences)?"
                    ),
                },
                {
                    "type": "score",
                    "name": "understanding",
                    "instructions": "Rate the learner's demonstrated understanding.",
                    "levels": UNDERSTANDING_LEVELS,
                },
            ],
        )
        by_name = _answers_by_name(decision)
        pred = by_name.get("answer_correct") or {}
        score_ans = by_name.get("understanding") or {}
        passed = pred.get("type") == "predicate" and float(pred.get("probability") or 0) >= 0.5
        understanding = (
            float(score_ans.get("score"))
            if score_ans.get("type") == "score" and score_ans.get("score") is not None
            else (3.0 if passed else 0.0)
        )
        # Normalize 0..3 index average → 0..1 for mind map.
        understanding_01 = max(0.0, min(1.0, understanding / 3.0))

        rating = {
            "question_id": q["question_id"],
            "topic": q.get("topic"),
            "answer": answer_text,
            "passed": passed,
            "probability_correct": float(pred.get("probability") or 0.0)
            if pred.get("type") == "predicate"
            else None,
            "understanding": understanding_01,
            "understanding_raw": understanding,
        }
        diag["ratings"].append(rating)
        diag["cursor"] = cursor + 1
        span.update(
            output={
                "passed": passed,
                "understanding": understanding_01,
                "cursor": diag["cursor"],
            }
        )

    done = diag["cursor"] >= len(questions)
    next_question = None
    if done:
        session["phase"] = "chapter_pending"
        session = _build_mind_map_and_topics(session, decision_fn=decide)
    else:
        nq = questions[diag["cursor"]]
        next_question = _public_question(
            nq, index=diag["cursor"], total=len(questions)
        )

    save_session(session)
    return {
        "session_id": session_id,
        "phase": session["phase"],
        "scored": {
            "question_id": q["question_id"],
            "passed": passed,
            "understanding": understanding_01,
        },
        "done": done,
        "question": next_question,
        "mind_map": session.get("mind_map") if done else None,
        "chapter_topics": (session.get("chapter") or {}).get("topics") if done else None,
    }


def _build_mind_map_and_topics(
    session: dict[str, Any],
    *,
    decision_fn: DecisionFn,
) -> dict[str, Any]:
    """Decisions: growth areas + choose exactly 5 chapter topics from gaps."""
    ratings = list(session["diagnostic"]["ratings"])
    topics_seen = []
    for r in ratings:
        t = str(r.get("topic") or "").strip()
        if t and t not in topics_seen:
            topics_seen.append(t)

    with traced_span(
        "tutor.mind_map",
        trace_name="tutor-mind-map",
        metadata={"session_id": session["session_id"]},
        tags=["tutor", "decisions"],
        input={"n_ratings": len(ratings)},
    ) as span:
        evidence = {
            "subject": session["subject"],
            "ratings": [
                {
                    "topic": r.get("topic"),
                    "passed": r.get("passed"),
                    "understanding": r.get("understanding"),
                }
                for r in ratings
            ],
            "candidate_topics": topics_seen
            or [f"{session['subject']} fundamentals", f"{session['subject']} practice"],
        }
        # Expand candidates so Decisions always has ≥5 choices when possible.
        candidates = list(evidence["candidate_topics"])
        fillers = [
            f"{session['subject']} foundations",
            f"{session['subject']} core mechanisms",
            f"{session['subject']} practical usage",
            f"{session['subject']} pitfalls",
            f"{session['subject']} advanced ideas",
            f"{session['subject']} evaluation",
        ]
        for f in fillers:
            if f not in candidates:
                candidates.append(f)
            if len(candidates) >= 8:
                break

        # Build mind nodes from ratings first (local), then Decisions picks growth + chapter topics.
        nodes = []
        for r in ratings:
            nodes.append(
                {
                    "topic": r.get("topic"),
                    "understanding": r.get("understanding"),
                    "status": "known"
                    if float(r.get("understanding") or 0) >= 0.66
                    else ("learning" if float(r.get("understanding") or 0) >= 0.33 else "gap"),
                    "source": "diagnostic",
                }
            )

        # Growth area: choice among weak topics + "balanced_review"
        weak = [
            str(n["topic"])
            for n in nodes
            if n.get("status") in {"gap", "learning"} and n.get("topic")
        ] or candidates[:3]
        growth_choices = [{"value": t, "description": f"Prioritize growth in {t}."} for t in weak[:6]]
        growth_choices.append(
            {
                "value": "balanced_review",
                "description": "No single weak area; review evenly.",
            }
        )

        decision = decision_fn(
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "Update the learner mind map and choose the next "
                                f"study chapter topics. Need exactly {CHAPTER_TOPIC_COUNT} topics."
                            ),
                        },
                        {"type": "input_json", "data": evidence},
                    ],
                }
            ],
            questions=[
                {
                    "type": "choice",
                    "name": "primary_growth_area",
                    "instructions": "Which area should the learner grow first?",
                    "choices": growth_choices,
                },
                {
                    "type": "predicate",
                    "name": "needs_remediation",
                    "instructions": (
                        "Does the diagnostic show meaningful gaps that need remediation "
                        "before advancing?"
                    ),
                },
            ],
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

        # Pick 5 chapter topics: prioritize gaps, then candidates (deterministic after Decisions growth).
        chapter_topics: list[str] = []
        if growth_area != "balanced_review" and growth_area not in chapter_topics:
            chapter_topics.append(growth_area)
        for n in nodes:
            t = str(n.get("topic") or "")
            if n.get("status") == "gap" and t and t not in chapter_topics:
                chapter_topics.append(t)
            if len(chapter_topics) >= CHAPTER_TOPIC_COUNT:
                break
        for t in candidates:
            if t not in chapter_topics:
                chapter_topics.append(t)
            if len(chapter_topics) >= CHAPTER_TOPIC_COUNT:
                break
        chapter_topics = chapter_topics[:CHAPTER_TOPIC_COUNT]
        while len(chapter_topics) < CHAPTER_TOPIC_COUNT:
            chapter_topics.append(f"{session['subject']} topic {len(chapter_topics) + 1}")

        session["mind_map"] = {
            "nodes": nodes,
            "growth_areas": [growth_area] if growth_area != "balanced_review" else weak[:3],
            "needs_remediation": needs_remediation,
            "updated_at": _utc_now(),
        }
        session["chapter"] = {
            "topics": chapter_topics,
            "title": None,
            "sections": None,
            "generated": False,
        }
        span.update(
            output={
                "growth_area": growth_area,
                "chapter_topics": chapter_topics,
                "needs_remediation": needs_remediation,
            }
        )
    return session


def get_chapter(
    *,
    session_id: str,
    retrieve_fn: RetrieveFn | None = None,
    chat_fn: ChatFn | None = None,
    decision_fn: DecisionFn | None = None,
) -> dict[str, Any]:
    """Return the 5-topic chapter; generate content via Chat+RAG on first call."""
    session = load_session(session_id)
    chapter = session.get("chapter")
    if not chapter or not chapter.get("topics"):
        raise ValueError("chapter topics not ready — finish diagnostic first")

    if chapter.get("generated") and chapter.get("sections"):
        return _public_chapter(session)

    if session.get("phase") not in {"chapter_pending", "ready", "tested", "complete"}:
        # Allow generation once topics exist.
        pass

    retrieve_impl = retrieve_fn or retrieve
    chat_impl = chat_fn or (
        lambda **kw: chat_complete(system=kw["system"], user=kw["user"])
    )
    # decision_fn reserved for future re-ranking of topic order; topics already set.
    _ = decision_fn

    topics = list(chapter["topics"])[:CHAPTER_TOPIC_COUNT]
    with traced_span(
        "tutor.chapter",
        trace_name="tutor-chapter",
        metadata={"session_id": session_id, "n_topics": len(topics)},
        tags=["tutor", "chapter"],
        input={"topics": topics},
    ) as span:
        sections: list[dict[str, Any]] = []
        test_questions: list[dict[str, Any]] = []
        for i, topic in enumerate(topics):
            hits = retrieve_impl(
                f"{session['subject']}: {topic}",
                k=int(session.get("retrieve_k") or 6),
                doc_id=session.get("doc_id"),
                topics=session.get("topics") or None,
            )
            contexts = _contexts_blob(hits, max_chars=6_000)
            system = (
                "You are a concise technical tutor. Write chapter content grounded "
                "in the provided excerpts. Return ONLY JSON."
            )
            user = (
                f"Subject: {session['subject']}\nTopic {i + 1}/{CHAPTER_TOPIC_COUNT}: {topic}\n"
                "Return JSON: "
                '{"title":"...","content":"2-4 short paragraphs for study",'
                '"test_prompt":"one open question to test this topic (no hints)",'
                '"rubric":"teacher-only grading notes"}\n\n'
                f"Context excerpts:\n{contexts or '(no hits)'}"
            )
            raw = chat_impl(system=system, user=user)
            try:
                parsed = _extract_json(raw)
            except (json.JSONDecodeError, TypeError):
                parsed = {
                    "title": topic,
                    "content": raw,
                    "test_prompt": f"Explain {topic} in the context of {session['subject']}.",
                    "rubric": "Look for accurate core ideas.",
                }
            title = str(parsed.get("title") or topic).strip()
            content = str(parsed.get("content") or "").strip()
            sections.append(
                {
                    "topic": topic,
                    "title": title,
                    "content": content,
                    "chunk_ids": [h.get("chunk_id") for h in hits],
                }
            )
            test_questions.append(
                {
                    "question_id": f"test-{i + 1}",
                    "topic": topic,
                    "prompt": str(
                        parsed.get("test_prompt")
                        or f"Explain {topic} in the context of {session['subject']}."
                    ).strip(),
                    "rubric": str(parsed.get("rubric") or "").strip(),
                }
            )

        chapter["title"] = f"{session['subject']}: five-topic study chapter"
        chapter["sections"] = sections
        chapter["generated"] = True
        session["chapter"] = chapter
        session["test"] = {
            "questions": test_questions,
            "ratings": [],
            "submitted": False,
            "explanation": None,
        }
        session["phase"] = "ready"
        save_session(session)
        span.update(output={"sections": len(sections)})

    return _public_chapter(session)


def _public_chapter(session: dict[str, Any]) -> dict[str, Any]:
    chapter = session.get("chapter") or {}
    sections = []
    for s in chapter.get("sections") or []:
        sections.append(
            {
                "topic": s.get("topic"),
                "title": s.get("title"),
                "content": s.get("content"),
            }
        )
    test_qs = []
    for i, q in enumerate((session.get("test") or {}).get("questions") or []):
        test_qs.append(_public_question(q, index=i, total=CHAPTER_TOPIC_COUNT))
    return {
        "session_id": session["session_id"],
        "phase": session.get("phase"),
        "title": chapter.get("title"),
        "topics": list(chapter.get("topics") or []),
        "sections": sections,
        "test_questions": test_qs,
    }


def submit_test(
    *,
    session_id: str,
    answers: list[dict[str, Any]],
    explain: bool = True,
    decision_fn: DecisionFn | None = None,
    chat_fn: ChatFn | None = None,
) -> dict[str, Any]:
    """Grade chapter test via Decisions; optional Chat explanation after."""
    session = load_session(session_id)
    if not session.get("test") or not session["test"].get("questions"):
        raise ValueError("chapter/test not ready — call GET /tutor/chapter first")
    if session["test"].get("submitted"):
        raise ValueError("test already submitted")

    decide = decision_fn or create_decision
    chat_impl = chat_fn or (
        lambda **kw: chat_complete(system=kw["system"], user=kw["user"])
    )

    questions = list(session["test"]["questions"])
    answer_map: dict[str, str] = {}
    for item in answers:
        if not isinstance(item, dict):
            continue
        qid = str(item.get("question_id") or "").strip()
        if qid:
            answer_map[qid] = str(item.get("answer") or "").strip()
    # Also allow positional answers without ids.
    if not answer_map and len(answers) == len(questions):
        for q, item in zip(questions, answers):
            if isinstance(item, dict):
                answer_map[q["question_id"]] = str(item.get("answer") or "").strip()
            else:
                answer_map[q["question_id"]] = str(item or "").strip()

    ratings: list[dict[str, Any]] = []
    with traced_span(
        "tutor.test",
        trace_name="tutor-test",
        metadata={"session_id": session_id},
        tags=["tutor", "decisions", "test"],
        input={"n_questions": len(questions)},
    ) as span:
        for q in questions:
            qid = q["question_id"]
            ans = answer_map.get(qid, "")
            evidence = (
                f"Subject: {session['subject']}\n"
                f"Topic: {q.get('topic')}\n"
                f"Question: {q.get('prompt')}\n"
                f"Teacher rubric: {q.get('rubric') or 'n/a'}\n"
                f"Learner answer: {ans or '(empty)'}"
            )
            decision = decide(
                input=evidence,
                questions=[
                    {
                        "type": "predicate",
                        "name": "answer_correct",
                        "instructions": (
                            "Does the learner answer correctly and adequately cover "
                            "the topic question?"
                        ),
                    },
                    {
                        "type": "score",
                        "name": "understanding",
                        "instructions": "Rate understanding of this chapter topic.",
                        "levels": UNDERSTANDING_LEVELS,
                    },
                ],
            )
            by_name = _answers_by_name(decision)
            pred = by_name.get("answer_correct") or {}
            score_ans = by_name.get("understanding") or {}
            passed = (
                pred.get("type") == "predicate"
                and float(pred.get("probability") or 0) >= 0.5
            )
            understanding = (
                float(score_ans.get("score"))
                if score_ans.get("type") == "score" and score_ans.get("score") is not None
                else (3.0 if passed else 0.0)
            )
            understanding_01 = max(0.0, min(1.0, understanding / 3.0))
            ratings.append(
                {
                    "question_id": qid,
                    "topic": q.get("topic"),
                    "answer": ans,
                    "passed": passed,
                    "probability_correct": float(pred.get("probability") or 0.0)
                    if pred.get("type") == "predicate"
                    else None,
                    "understanding": understanding_01,
                }
            )
        span.update(
            output={
                "passed_count": sum(1 for r in ratings if r["passed"]),
                "n": len(ratings),
            }
        )

    # Update mind map nodes from test.
    nodes = list((session.get("mind_map") or {}).get("nodes") or [])
    by_topic = {str(n.get("topic")): n for n in nodes if n.get("topic")}
    for r in ratings:
        t = str(r.get("topic") or "")
        status = (
            "known"
            if r["understanding"] >= 0.66
            else ("learning" if r["understanding"] >= 0.33 else "gap")
        )
        if t in by_topic:
            by_topic[t]["understanding"] = r["understanding"]
            by_topic[t]["status"] = status
            by_topic[t]["source"] = "chapter_test"
        else:
            nodes.append(
                {
                    "topic": t,
                    "understanding": r["understanding"],
                    "status": status,
                    "source": "chapter_test",
                }
            )
    mind = session.get("mind_map") or {"nodes": [], "growth_areas": []}
    mind["nodes"] = nodes
    mind["updated_at"] = _utc_now()
    session["mind_map"] = mind

    explanation = None
    if explain:
        with traced_span(
            "tutor.test.explain",
            trace_name="tutor-test-explain",
            metadata={"session_id": session_id},
            tags=["tutor", "chat"],
            input={"n": len(ratings)},
        ) as span:
            system = (
                "You explain chapter-test results AFTER the quiz. Be encouraging "
                "and specific. Do not invent sources beyond the topics listed."
            )
            user = (
                f"Subject: {session['subject']}\n"
                f"Results JSON:\n{json.dumps(ratings, ensure_ascii=False)}\n"
                "Write a short post-test explanation (3-6 sentences) covering strengths "
                "and what to review next."
            )
            explanation = chat_impl(system=system, user=user)
            span.update(output={"chars": len(explanation or "")})

    session["test"]["ratings"] = ratings
    session["test"]["submitted"] = True
    session["test"]["explanation"] = explanation
    session["phase"] = "tested"
    session = _plan_next_chapter(session, decision_fn=decide)
    save_session(session)

    return {
        "session_id": session_id,
        "phase": session["phase"],
        "results": [
            {
                "question_id": r["question_id"],
                "topic": r["topic"],
                "passed": r["passed"],
                "understanding": r["understanding"],
            }
            for r in ratings
        ],
        "passed_count": sum(1 for r in ratings if r["passed"]),
        "total": len(ratings),
        "explanation": explanation,
        "mind_map": session.get("mind_map"),
        "next_chapter": session.get("next_chapter"),
    }


def _plan_next_chapter(
    session: dict[str, Any],
    *,
    decision_fn: DecisionFn,
) -> dict[str, Any]:
    mind = session.get("mind_map") or {}
    nodes = list(mind.get("nodes") or [])
    gaps = [str(n.get("topic")) for n in nodes if n.get("status") == "gap" and n.get("topic")]
    learning = [
        str(n.get("topic")) for n in nodes if n.get("status") == "learning" and n.get("topic")
    ]
    candidates = gaps + learning
    fillers = [
        f"{session['subject']} deeper practice",
        f"{session['subject']} edge cases",
        f"{session['subject']} systems view",
        f"{session['subject']} comparison to alternatives",
        f"{session['subject']} hands-on checklist",
    ]
    for f in fillers:
        if f not in candidates:
            candidates.append(f)
    candidates = candidates[:8] or [f"{session['subject']} review"]

    with traced_span(
        "tutor.next_chapter",
        trace_name="tutor-next-chapter",
        metadata={"session_id": session["session_id"]},
        tags=["tutor", "decisions"],
        input={"candidates": candidates},
    ) as span:
        choices = [
            {"value": t, "description": f"Next chapter focus: {t}."} for t in candidates
        ]
        decision = decision_fn(
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "Plan the learner's next chapter after the current "
                                f"{CHAPTER_TOPIC_COUNT}-topic chapter test."
                            ),
                        },
                        {
                            "type": "input_json",
                            "data": {
                                "subject": session["subject"],
                                "mind_map": mind,
                                "test_ratings": (session.get("test") or {}).get("ratings"),
                                "candidates": candidates,
                            },
                        },
                    ],
                }
            ],
            questions=[
                {
                    "type": "choice",
                    "name": "next_focus",
                    "instructions": "Choose the primary focus for the next chapter.",
                    "choices": choices,
                },
                {
                    "type": "predicate",
                    "name": "repeat_weak_topics",
                    "instructions": (
                        "Should the next chapter largely revisit weak/gap topics "
                        "from the mind map?"
                    ),
                },
            ],
        )
        by_name = _answers_by_name(decision)
        focus_ans = by_name.get("next_focus") or {}
        focus = (
            str(focus_ans.get("choice"))
            if focus_ans.get("type") == "choice" and focus_ans.get("choice") is not None
            else candidates[0]
        )
        repeat_ans = by_name.get("repeat_weak_topics") or {}
        repeat_weak = (
            repeat_ans.get("type") == "predicate"
            and float(repeat_ans.get("probability") or 0) >= 0.5
        )

        next_topics: list[str] = [focus]
        pool = gaps + learning + candidates if repeat_weak else candidates
        for t in pool:
            if t not in next_topics:
                next_topics.append(t)
            if len(next_topics) >= CHAPTER_TOPIC_COUNT:
                break
        while len(next_topics) < CHAPTER_TOPIC_COUNT:
            next_topics.append(f"{session['subject']} next-{len(next_topics) + 1}")

        session["next_chapter"] = {
            "focus": focus,
            "topics": next_topics[:CHAPTER_TOPIC_COUNT],
            "repeat_weak_topics": repeat_weak,
            "planned_at": _utc_now(),
        }
        session["phase"] = "complete"
        span.update(output=session["next_chapter"])
    return session


def get_next_chapter(session_id: str) -> dict[str, Any]:
    session = load_session(session_id)
    plan = session.get("next_chapter")
    if not plan:
        raise ValueError("next chapter not planned — submit the chapter test first")
    return {
        "session_id": session_id,
        "phase": session.get("phase"),
        "next_chapter": plan,
    }


def get_mind_map(session_id: str) -> dict[str, Any]:
    session = load_session(session_id)
    return {
        "session_id": session_id,
        "phase": session.get("phase"),
        "mind_map": session.get("mind_map") or {"nodes": [], "growth_areas": []},
    }


def get_session(session_id: str) -> dict[str, Any]:
    session = load_session(session_id)
    # Public snapshot — strip rubrics.
    diag_qs = [
        _public_question(q, index=i, total=len(session["diagnostic"]["questions"]))
        for i, q in enumerate(session.get("diagnostic", {}).get("questions") or [])
    ]
    return {
        "session_id": session_id,
        "subject": session.get("subject"),
        "doc_id": session.get("doc_id"),
        "topics": session.get("topics"),
        "phase": session.get("phase"),
        "diagnostic_cursor": session.get("diagnostic", {}).get("cursor"),
        "diagnostic_question_count": len(diag_qs),
        "mind_map": session.get("mind_map"),
        "chapter_topics": (session.get("chapter") or {}).get("topics"),
        "chapter_generated": bool((session.get("chapter") or {}).get("generated")),
        "test_submitted": bool((session.get("test") or {}).get("submitted")),
        "next_chapter": session.get("next_chapter"),
        "models": session.get("models"),
        "created_at": session.get("created_at"),
        "updated_at": session.get("updated_at"),
    }
