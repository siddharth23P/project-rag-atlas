"""Adaptive RAG learning tutor: diagnostic → mind map → chapters → deferred coaching.

Model split (prefs):
- Decisions API (``gpt-6-luna`` only): scoring, pass/fail, growth areas,
  topic/chapter choice, mind-node updates, next-chapter plan.
- Chat (``gpt-4.1-mini``): diagnostic Qs, chapter content, deferred coaching
  (revealed at chapter N+2 — never immediately after a miss).
- Embeddings + ``rag.retrieve``: grounding over ``research_chunks_v1``.

Scoring preference: reward hit-and-trial / stronger reasoning; downrank
low-effort noob-level answers.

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

from backend import demo_lab
from backend import mind_graph as mind_graph_svc
from rag.config.paths import DATA_DIR
from rag.config.settings import get_settings
from rag.observability.langfuse_tracing import traced_span
from rag.retrieve import retrieve

DECISIONS_MODEL = "gpt-6-luna"
DECISIONS_URL = "https://api.openai.com/v1/decisions"
DEFAULT_DIAGNOSTIC_N = 5
CHAPTER_TOPIC_COUNT = 5
DEFERRED_OFFSET = 2  # chapter N misses surface in chapter N+2
SESSIONS_DIR = DATA_DIR / "tutor_sessions"

RetrieveFn = Callable[..., list[dict[str, Any]]]
DecisionFn = Callable[..., dict[str, Any]]
ChatFn = Callable[..., str]

# Reasoning-weighted understanding levels for Decisions score questions.
UNDERSTANDING_LEVELS = [
    {
        "label": "none",
        "description": (
            "Wrong, empty, unrelated, or pure buzzwords with no mechanism. "
            "Also: copy of the question restated as an answer."
        ),
    },
    {
        "label": "partial",
        "description": (
            "Low-effort / noob-level: a basic one-liner or vague textbook platitude "
            "that names a concept but shows little reasoning, no trade-offs, and no "
            "how/why chain. Some correct fragments only."
        ),
    },
    {
        "label": "solid",
        "description": (
            "Correct core ideas with some causal or structural reasoning. Mentions "
            "how pieces connect, not only what they are called."
        ),
    },
    {
        "label": "strong",
        "description": (
            "Hit-and-trial or exploratory reasoning: works through alternatives, "
            "trade-offs, failure modes, or multi-step mechanism. Shows how the "
            "learner arrived at the answer — reward this highest."
        ),
    },
]

CORRECTNESS_INSTRUCTIONS = (
    "Does the learner answer correctly with meaningful substance? Prefer answers "
    "that demonstrate reasoning (causal steps, trade-offs, hit-and-trial exploration) "
    "over fluent but shallow noob-level one-liners. A vague buzzword dump that "
    "happens to name the right topic should still score as weaker evidence of "
    "correctness than a reasoned partial answer."
)

UNDERSTANDING_INSTRUCTIONS = (
    "Rate demonstrated understanding with a bias toward reasoning quality. "
    "Reward hit-and-trial / stronger multi-step reasoning with higher levels. "
    "Assign lower levels to low-effort basic noob-level explanations even when "
    "they are loosely on-topic."
)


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


def _answer_rating_questions() -> list[dict[str, Any]]:
    return [
        {
            "type": "predicate",
            "name": "answer_correct",
            "instructions": CORRECTNESS_INSTRUCTIONS,
        },
        {
            "type": "score",
            "name": "understanding",
            "instructions": UNDERSTANDING_INSTRUCTIONS,
            "levels": UNDERSTANDING_LEVELS,
        },
    ]


def _parse_rating(decision: dict[str, Any]) -> tuple[bool, float, float]:
    by_name = _answers_by_name(decision)
    pred = by_name.get("answer_correct") or {}
    score_ans = by_name.get("understanding") or {}
    passed = pred.get("type") == "predicate" and float(pred.get("probability") or 0) >= 0.5
    understanding = (
        float(score_ans.get("score"))
        if score_ans.get("type") == "score" and score_ans.get("score") is not None
        else (3.0 if passed else 0.0)
    )
    understanding_01 = max(0.0, min(1.0, understanding / 3.0))
    prob = (
        float(pred.get("probability") or 0.0)
        if pred.get("type") == "predicate"
        else None
    )
    return passed, understanding_01, understanding if prob is None else understanding


def _parse_rating_full(decision: dict[str, Any]) -> dict[str, Any]:
    by_name = _answers_by_name(decision)
    pred = by_name.get("answer_correct") or {}
    score_ans = by_name.get("understanding") or {}
    passed = pred.get("type") == "predicate" and float(pred.get("probability") or 0) >= 0.5
    understanding = (
        float(score_ans.get("score"))
        if score_ans.get("type") == "score" and score_ans.get("score") is not None
        else (3.0 if passed else 0.0)
    )
    understanding_01 = max(0.0, min(1.0, understanding / 3.0))
    return {
        "passed": passed,
        "probability_correct": float(pred.get("probability") or 0.0)
        if pred.get("type") == "predicate"
        else None,
        "understanding": understanding_01,
        "understanding_raw": understanding,
    }


def _is_miss(rating: dict[str, Any]) -> bool:
    """Queue deferred coaching for fails and low-effort / weak understanding."""
    if not rating.get("passed"):
        return True
    return float(rating.get("understanding") or 0) < 0.66


def _queue_deferred(
    session: dict[str, Any],
    *,
    source: str,
    source_chapter: int,
    topic: str | None,
    question: str | None,
    learner_answer: str,
    rubric: str | None,
    rating: dict[str, Any],
    question_id: str | None = None,
) -> None:
    if not _is_miss(rating):
        return
    items = list(session.get("deferred_corrections") or [])
    items.append(
        {
            "id": uuid.uuid4().hex[:12],
            "source": source,
            "source_chapter": int(source_chapter),
            "reveal_at_chapter": int(source_chapter) + DEFERRED_OFFSET,
            "question_id": question_id,
            "topic": topic,
            "question": question,
            "learner_answer": learner_answer,
            "rubric": rubric or "",
            "passed": bool(rating.get("passed")),
            "understanding": rating.get("understanding"),
            "coaching": None,
            "revealed": False,
            "queued_at": _utc_now(),
        }
    )
    session["deferred_corrections"] = items


def _public_deferred(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": item.get("id"),
        "source": item.get("source"),
        "source_chapter": item.get("source_chapter"),
        "reveal_at_chapter": item.get("reveal_at_chapter"),
        "topic": item.get("topic"),
        "question": item.get("question"),
        "coaching": item.get("coaching"),
        # Intentionally omit learner_answer + rubric from public until coached;
        # coaching text may reference the miss without dumping the raw answer key.
    }


def _materialize_deferred_coaching(
    session: dict[str, Any],
    *,
    chapter_index: int,
    chat_fn: ChatFn,
) -> list[dict[str, Any]]:
    """Generate Chat coaching for items due at this chapter (N+2 rule)."""
    due = [
        d
        for d in (session.get("deferred_corrections") or [])
        if int(d.get("reveal_at_chapter") or -1) == int(chapter_index)
    ]
    if not due:
        return []

    with traced_span(
        "tutor.deferred",
        trace_name="tutor-deferred-coaching",
        metadata={
            "session_id": session["session_id"],
            "chapter_index": chapter_index,
            "n": len(due),
        },
        tags=["tutor", "chat", "deferred"],
        input={"chapter_index": chapter_index},
    ) as span:
        for item in due:
            if item.get("revealed") and item.get("coaching"):
                continue
            system = (
                "You coach a learner on a past mistake — revealed two chapters later. "
                "Be clear, specific, and mechanistic. Do not scold. Return plain text."
            )
            user = (
                f"Subject: {session['subject']}\n"
                f"Original chapter: {item.get('source_chapter')}\n"
                f"Topic: {item.get('topic')}\n"
                f"Question: {item.get('question')}\n"
                f"Learner answer then: {item.get('learner_answer') or '(empty)'}\n"
                f"Teacher rubric: {item.get('rubric') or 'n/a'}\n"
                f"Understanding then: {item.get('understanding')}\n\n"
                "Write 2-4 sentences explaining the gap and the stronger reasoning "
                "pattern they should practice (hit-and-trial / causal steps)."
            )
            item["coaching"] = chat_fn(system=system, user=user)
            item["revealed"] = True
            item["revealed_at"] = _utc_now()
        span.update(output={"coached": len(due)})

    # Write back into session list by id
    by_id = {d["id"]: d for d in due if d.get("id")}
    merged = []
    for d in session.get("deferred_corrections") or []:
        merged.append(by_id.get(d.get("id"), d))
    session["deferred_corrections"] = merged
    return [_public_deferred(d) for d in due]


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
            "grounded ONLY in the context excerpts. Prefer questions that invite "
            "reasoning (why/how/trade-offs), not yes/no recall.\n"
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
            while len(questions) < n_questions:
                i = len(questions) + 1
                questions.append(
                    {
                        "question_id": f"diag-{i}",
                        "topic": f"{subject}-core-{i}",
                        "prompt": (
                            f"Reason step-by-step about one core idea in {subject} "
                            f"(item {i}): what it is, why it matters, and a trade-off."
                        ),
                        "rubric": "Look for causal reasoning, not buzzwords.",
                    }
                )

        session_id = uuid.uuid4().hex
        session: dict[str, Any] = {
            "session_id": session_id,
            "subject": subject,
            "doc_id": doc_id,
            "topics": list(topics or []),
            "phase": "diagnostic",
            "chapter_index": 0,  # diagnostic epoch; first study chapter becomes 1
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "retrieve_k": k,
            "chunk_ids": [h.get("chunk_id") for h in hits],
            "diagnostic": {
                "questions": questions,
                "cursor": 0,
                "ratings": [],
            },
            "mind_map": mind_graph_svc.empty_graph(subject),
            "chapter": None,
            "test": None,
            "next_chapter": None,
            "deferred_corrections": [],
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
        "chapter_index": 0,
        "question": _public_question(first, index=0, total=len(questions)),
        "done": False,
    }


def answer_diagnostic(
    *,
    session_id: str,
    answer: str,
    decision_fn: DecisionFn | None = None,
) -> dict[str, Any]:
    """Score one diagnostic answer via Decisions; queue deferred misses (→ ch 2)."""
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
            f"Learner answer: {answer_text or '(empty)'}\n\n"
            "Scoring preference: reward hit-and-trial / stronger reasoning; "
            "downrank low-effort noob-level answers."
        )
        decision = decide(input=evidence, questions=_answer_rating_questions())
        parsed = _parse_rating_full(decision)
        rating = {
            "question_id": q["question_id"],
            "topic": q.get("topic"),
            "answer": answer_text,
            **parsed,
        }
        diag["ratings"].append(rating)
        diag["cursor"] = cursor + 1
        _queue_deferred(
            session,
            source="diagnostic",
            source_chapter=0,
            topic=q.get("topic"),
            question=q.get("prompt"),
            learner_answer=answer_text,
            rubric=q.get("rubric"),
            rating=rating,
            question_id=q["question_id"],
        )
        span.update(
            output={
                "passed": rating["passed"],
                "understanding": rating["understanding"],
                "cursor": diag["cursor"],
                "deferred_queued": _is_miss(rating),
            }
        )

    done = diag["cursor"] >= len(questions)
    next_question = None
    if done:
        session["phase"] = "chapter_pending"
        session["chapter_index"] = 1
        session = _build_mind_map_and_topics(session, decision_fn=decide)
    else:
        nq = questions[diag["cursor"]]
        next_question = _public_question(
            nq, index=diag["cursor"], total=len(questions)
        )

    save_session(session)
    # Never return coaching / explanations during diagnostic Q&A.
    return {
        "session_id": session_id,
        "phase": session["phase"],
        "chapter_index": session.get("chapter_index", 0),
        "scored": {
            "question_id": q["question_id"],
            "passed": rating["passed"],
            "understanding": rating["understanding"],
        },
        "done": done,
        "question": next_question,
        "mind_map": mind_graph_svc.public_graph(session.get("mind_map")) if done else None,
        "chapter_topics": (session.get("chapter") or {}).get("topics") if done else None,
        "deferred_pending_count": sum(
            1
            for d in (session.get("deferred_corrections") or [])
            if not d.get("revealed")
        ),
    }


def _build_mind_map_and_topics(
    session: dict[str, Any],
    *,
    decision_fn: DecisionFn,
) -> dict[str, Any]:
    """Decisions updates graph nodes/edges; pick exactly 5 chapter topics from gaps."""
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
        tags=["tutor", "decisions", "mind-graph"],
        input={"n_ratings": len(ratings)},
    ) as span:
        graph = mind_graph_svc.decisions_update_graph(
            session.get("mind_map"),
            subject=session["subject"],
            ratings=ratings,
            decision_fn=decision_fn,
            source="diagnostic",
        )
        session["mind_map"] = graph

        candidates = list(topics_seen)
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

        growth_area = (graph.get("growth_areas") or [None])[0] or "balanced_review"
        chapter_topics: list[str] = []
        if growth_area != "balanced_review" and growth_area not in chapter_topics:
            chapter_topics.append(growth_area)
        for n in graph.get("nodes") or []:
            t = str(n.get("label") or "")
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

        idx = int(session.get("chapter_index") or 1)
        session["chapter"] = {
            "index": idx,
            "topics": chapter_topics,
            "title": None,
            "sections": None,
            "generated": False,
            "demos": [],
        }
        span.update(
            output={
                "growth_area": growth_area,
                "chapter_topics": chapter_topics,
                "needs_remediation": graph.get("needs_remediation"),
                "chapter_index": idx,
                "n_nodes": len(graph.get("nodes") or []),
                "n_edges": len(graph.get("edges") or []),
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
    """Return the 5-topic chapter; surface deferred coaching due at this index."""
    session = load_session(session_id)
    chapter = session.get("chapter")
    if not chapter or not chapter.get("topics"):
        raise ValueError("chapter topics not ready — finish diagnostic first")

    retrieve_impl = retrieve_fn or retrieve
    chat_impl = chat_fn or (
        lambda **kw: chat_complete(system=kw["system"], user=kw["user"])
    )
    _ = decision_fn
    chapter_index = int(session.get("chapter_index") or chapter.get("index") or 1)

    if chapter.get("generated") and chapter.get("sections"):
        if not chapter.get("demos"):
            chapter["demos"] = demo_lab.resolve_demos_for_topics(
                list(chapter.get("topics") or []), limit=3
            )
            session["chapter"] = chapter
        deferred = _materialize_deferred_coaching(
            session, chapter_index=chapter_index, chat_fn=chat_impl
        )
        save_session(session)
        return _public_chapter(session, deferred_coaching=deferred)

    topics = list(chapter["topics"])[:CHAPTER_TOPIC_COUNT]
    with traced_span(
        "tutor.chapter",
        trace_name="tutor-chapter",
        metadata={
            "session_id": session_id,
            "n_topics": len(topics),
            "chapter_index": chapter_index,
        },
        tags=["tutor", "chapter"],
        input={"topics": topics, "chapter_index": chapter_index},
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
                "in the provided excerpts. Emphasize mechanisms and trade-offs so "
                "learners can practice stronger reasoning. Return ONLY JSON."
            )
            user = (
                f"Subject: {session['subject']}\n"
                f"Chapter {chapter_index}, topic {i + 1}/{CHAPTER_TOPIC_COUNT}: {topic}\n"
                "Return JSON: "
                '{"title":"...","content":"2-4 short paragraphs for study",'
                '"test_prompt":"one open question that invites reasoning (why/how/trade-off), no hints",'
                '"rubric":"teacher-only grading notes emphasizing reasoning quality"}\n\n'
                f"Context excerpts:\n{contexts or '(no hits)'}"
            )
            raw = chat_impl(system=system, user=user)
            try:
                parsed = _extract_json(raw)
            except (json.JSONDecodeError, TypeError):
                parsed = {
                    "title": topic,
                    "content": raw,
                    "test_prompt": (
                        f"Reason about {topic} in {session['subject']}: "
                        "what it is, why it matters, and one trade-off."
                    ),
                    "rubric": "Reward causal reasoning over buzzwords.",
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
                    "question_id": f"ch{chapter_index}-test-{i + 1}",
                    "topic": topic,
                    "prompt": str(
                        parsed.get("test_prompt")
                        or (
                            f"Reason about {topic} in {session['subject']}: "
                            "mechanism + trade-off."
                        )
                    ).strip(),
                    "rubric": str(parsed.get("rubric") or "").strip(),
                }
            )

        # Attach interactive demos from the lab registry (MCP-seedable).
        demos = demo_lab.resolve_demos_for_topics(topics, limit=3)
        chapter["index"] = chapter_index
        chapter["title"] = f"{session['subject']} · Chapter {chapter_index}"
        chapter["sections"] = sections
        chapter["demos"] = demos
        chapter["generated"] = True
        session["chapter"] = chapter
        session["test"] = {
            "chapter_index": chapter_index,
            "questions": test_questions,
            "ratings": [],
            "submitted": False,
        }
        session["phase"] = "ready"
        deferred = _materialize_deferred_coaching(
            session, chapter_index=chapter_index, chat_fn=chat_impl
        )
        save_session(session)
        span.update(
            output={
                "sections": len(sections),
                "deferred": len(deferred),
                "demos": [d.get("id") for d in demos],
            }
        )

    return _public_chapter(session, deferred_coaching=deferred)


def _public_chapter(
    session: dict[str, Any],
    *,
    deferred_coaching: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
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
        "chapter_index": session.get("chapter_index") or chapter.get("index"),
        "title": chapter.get("title"),
        "topics": list(chapter.get("topics") or []),
        "sections": sections,
        "demos": list(chapter.get("demos") or []),
        "test_questions": test_qs,
        "deferred_coaching": deferred_coaching or [],
        "mind_map": mind_graph_svc.public_graph(session.get("mind_map")),
    }


def submit_test(
    *,
    session_id: str,
    answers: list[dict[str, Any]],
    explain: bool = False,  # ignored — coaching is deferred to N+2
    decision_fn: DecisionFn | None = None,
    chat_fn: ChatFn | None = None,
) -> dict[str, Any]:
    """Grade chapter test via Decisions; queue misses for chapter N+2. No immediate coaching."""
    _ = explain
    _ = chat_fn  # coaching deferred — Chat used later at reveal chapter
    session = load_session(session_id)
    if not session.get("test") or not session["test"].get("questions"):
        raise ValueError("chapter/test not ready — call GET /tutor/chapter first")
    if session["test"].get("submitted"):
        raise ValueError("test already submitted")

    decide = decision_fn or create_decision
    chapter_index = int(
        session.get("chapter_index")
        or (session.get("test") or {}).get("chapter_index")
        or 1
    )

    questions = list(session["test"]["questions"])
    answer_map: dict[str, str] = {}
    for item in answers:
        if not isinstance(item, dict):
            continue
        qid = str(item.get("question_id") or "").strip()
        if qid:
            answer_map[qid] = str(item.get("answer") or "").strip()
    if not answer_map and len(answers) == len(questions):
        for q, item in zip(questions, answers):
            if isinstance(item, dict):
                answer_map[q["question_id"]] = str(item.get("answer") or "").strip()
            else:
                answer_map[q["question_id"]] = str(item or "").strip()

    ratings: list[dict[str, Any]] = []
    deferred_queued = 0
    with traced_span(
        "tutor.test",
        trace_name="tutor-test",
        metadata={"session_id": session_id, "chapter_index": chapter_index},
        tags=["tutor", "decisions", "test"],
        input={"n_questions": len(questions)},
    ) as span:
        for q in questions:
            qid = q["question_id"]
            ans = answer_map.get(qid, "")
            evidence = (
                f"Subject: {session['subject']}\n"
                f"Chapter: {chapter_index}\n"
                f"Topic: {q.get('topic')}\n"
                f"Question: {q.get('prompt')}\n"
                f"Teacher rubric: {q.get('rubric') or 'n/a'}\n"
                f"Learner answer: {ans or '(empty)'}\n\n"
                "Scoring preference: reward hit-and-trial / stronger reasoning; "
                "downrank low-effort noob-level answers."
            )
            decision = decide(input=evidence, questions=_answer_rating_questions())
            parsed = _parse_rating_full(decision)
            rating = {
                "question_id": qid,
                "topic": q.get("topic"),
                "answer": ans,
                **parsed,
            }
            ratings.append(rating)
            before = len(session.get("deferred_corrections") or [])
            _queue_deferred(
                session,
                source="chapter_test",
                source_chapter=chapter_index,
                topic=q.get("topic"),
                question=q.get("prompt"),
                learner_answer=ans,
                rubric=q.get("rubric"),
                rating=rating,
                question_id=qid,
            )
            if len(session.get("deferred_corrections") or []) > before:
                deferred_queued += 1
        span.update(
            output={
                "passed_count": sum(1 for r in ratings if r["passed"]),
                "n": len(ratings),
                "deferred_queued": deferred_queued,
            }
        )

    session["mind_map"] = mind_graph_svc.decisions_update_graph(
        session.get("mind_map"),
        subject=session["subject"],
        ratings=ratings,
        decision_fn=decide,
        source="chapter_test",
    )

    session["test"]["ratings"] = ratings
    session["test"]["submitted"] = True
    session["phase"] = "tested"
    session = _plan_next_chapter(session, decision_fn=decide)
    save_session(session)

    return {
        "session_id": session_id,
        "phase": session["phase"],
        "chapter_index": chapter_index,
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
        # No immediate wrong-answer explanation — coaching deferred to N+2.
        "explanation": None,
        "coaching_deferred_to_chapter": chapter_index + DEFERRED_OFFSET
        if deferred_queued
        else None,
        "deferred_queued": deferred_queued,
        "mind_map": mind_graph_svc.public_graph(session.get("mind_map")),
        "next_chapter": session.get("next_chapter"),
    }


def _plan_next_chapter(
    session: dict[str, Any],
    *,
    decision_fn: DecisionFn,
) -> dict[str, Any]:
    mind = session.get("mind_map") or {}
    nodes = list(mind.get("nodes") or [])
    gaps = [
        str(n.get("label") or n.get("topic"))
        for n in nodes
        if n.get("status") == "gap" and (n.get("label") or n.get("topic"))
    ]
    learning = [
        str(n.get("label") or n.get("topic"))
        for n in nodes
        if n.get("status") == "learning" and (n.get("label") or n.get("topic"))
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
    chapter_index = int(session.get("chapter_index") or 1)

    with traced_span(
        "tutor.next_chapter",
        trace_name="tutor-next-chapter",
        metadata={"session_id": session["session_id"], "chapter_index": chapter_index},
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
                                f"Plan chapter {chapter_index + 1} after chapter "
                                f"{chapter_index} ({CHAPTER_TOPIC_COUNT} topics). "
                                "Prefer areas where reasoning was shallow."
                            ),
                        },
                        {
                            "type": "input_json",
                            "data": {
                                "subject": session["subject"],
                                "chapter_index": chapter_index,
                                "mind_map": mind,
                                "test_ratings": (session.get("test") or {}).get("ratings"),
                                "candidates": candidates,
                                "deferred_due_soon": [
                                    {
                                        "topic": d.get("topic"),
                                        "reveal_at_chapter": d.get("reveal_at_chapter"),
                                    }
                                    for d in (session.get("deferred_corrections") or [])
                                    if not d.get("revealed")
                                ],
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
            "from_chapter": chapter_index,
            "to_chapter": chapter_index + 1,
            "focus": focus,
            "topics": next_topics[:CHAPTER_TOPIC_COUNT],
            "repeat_weak_topics": repeat_weak,
            "planned_at": _utc_now(),
        }
        session["phase"] = "complete"
        span.update(output=session["next_chapter"])
    return session


def advance_chapter(
    *,
    session_id: str,
    decision_fn: DecisionFn | None = None,
) -> dict[str, Any]:
    """Materialize the planned next chapter (N → N+1) so deferred N+2 can surface later."""
    session = load_session(session_id)
    plan = session.get("next_chapter")
    if not plan or not plan.get("topics"):
        raise ValueError("next chapter not planned — submit the chapter test first")
    if not session.get("test") or not session["test"].get("submitted"):
        raise ValueError("finish the current chapter test before advancing")

    decide = decision_fn or create_decision
    _ = decide  # plan already decided; hook kept for future re-plan
    new_index = int(plan.get("to_chapter") or (int(session.get("chapter_index") or 1) + 1))
    session["chapter_index"] = new_index
    session["chapter"] = {
        "index": new_index,
        "topics": list(plan["topics"])[:CHAPTER_TOPIC_COUNT],
        "title": None,
        "sections": None,
        "generated": False,
    }
    session["test"] = None
    session["next_chapter"] = None
    session["phase"] = "chapter_pending"
    save_session(session)
    return {
        "session_id": session_id,
        "phase": session["phase"],
        "chapter_index": new_index,
        "chapter_topics": session["chapter"]["topics"],
        "deferred_due_here": [
            _public_deferred(d)
            for d in (session.get("deferred_corrections") or [])
            if int(d.get("reveal_at_chapter") or -1) == new_index
        ],
    }


def get_next_chapter(session_id: str) -> dict[str, Any]:
    session = load_session(session_id)
    plan = session.get("next_chapter")
    if not plan:
        raise ValueError("next chapter not planned — submit the chapter test first")
    return {
        "session_id": session_id,
        "phase": session.get("phase"),
        "chapter_index": session.get("chapter_index"),
        "next_chapter": plan,
    }


def get_mind_map(session_id: str) -> dict[str, Any]:
    session = load_session(session_id)
    graph = mind_graph_svc.public_graph(session.get("mind_map"))
    return {
        "session_id": session_id,
        "phase": session.get("phase"),
        "chapter_index": session.get("chapter_index"),
        "mind_map": graph,
        "deferred_pending_count": sum(
            1
            for d in (session.get("deferred_corrections") or [])
            if not d.get("revealed")
        ),
    }


def get_session(session_id: str) -> dict[str, Any]:
    session = load_session(session_id)
    diag_qs = session.get("diagnostic", {}).get("questions") or []
    return {
        "session_id": session_id,
        "subject": session.get("subject"),
        "doc_id": session.get("doc_id"),
        "topics": session.get("topics"),
        "phase": session.get("phase"),
        "chapter_index": session.get("chapter_index"),
        "diagnostic_cursor": session.get("diagnostic", {}).get("cursor"),
        "diagnostic_question_count": len(diag_qs),
        "mind_map": mind_graph_svc.public_graph(session.get("mind_map")),
        "chapter_topics": (session.get("chapter") or {}).get("topics"),
        "chapter_generated": bool((session.get("chapter") or {}).get("generated")),
        "test_submitted": bool((session.get("test") or {}).get("submitted")),
        "next_chapter": session.get("next_chapter"),
        "deferred_pending_count": sum(
            1
            for d in (session.get("deferred_corrections") or [])
            if not d.get("revealed")
        ),
        "deferred_corrections_public": [
            _public_deferred(d)
            for d in (session.get("deferred_corrections") or [])
            if d.get("revealed")
        ],
        "models": session.get("models"),
        "created_at": session.get("created_at"),
        "updated_at": session.get("updated_at"),
    }
