"""Adaptive RAG learning tutor — paper-pair loop.

Pipeline (locked):
1. Inventory ``research_chunks_v1``
2. Pick 2 random papers not yet at the active mastery gate
3. Build a mental model from retrieved chunks → seed graph
4. Diagnose understanding across *each* paper (Decisions scores; N+2 queue)
5. Coach with chapters + Q&A + MCP demos; update per-paper mastery %
6. When both papers ≥ gate, pick 2 new random papers and repeat
7. After corpus clears a gate, raise 80% → 90% → 95% → 100%

Model split (prefs — Decisions-first):
- Decisions ``gpt-6-luna``: inventory routing, paper pick readiness, mental-model
  structure, diagnostic Q structure, scores, mastery/gates, graph, chapter topics
- Chat ``gpt-4.1-mini``: **only** long free-form chapter / N+2 coaching prose
- Embeddings ``text-embedding-3-small`` + ``rag.retrieve``

Cost: stable ≥1024-token prompt prefixes + semantic cache (``tutor_cache``).
Sessions: ``data/tutor_sessions/``.
"""

from __future__ import annotations

import json
import os
import random
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
from openai import OpenAI

from backend import demo_lab
from backend import mind_graph as mind_graph_svc
from backend import tutor_cache
from rag.config.paths import DATA_DIR, META_DIR, meta_path_for
from rag.config.settings import get_settings
from rag.observability.langfuse_tracing import traced_span
from rag.retrieve import retrieve
from rag.retrieve.qdrant_ops import get_qdrant_client

DECISIONS_MODEL = "gpt-6-luna"
DECISIONS_URL = "https://api.openai.com/v1/decisions"
DEFAULT_DIAGNOSTIC_N = 6  # typically 3 per paper in the active pair
CHAPTER_TOPIC_COUNT = 5
DEFERRED_OFFSET = 2
MASTERY_GATES = (0.80, 0.90, 0.95, 1.00)
SESSIONS_DIR = DATA_DIR / "tutor_sessions"

# Learning-gap root causes (not UX friction). Diagnose why they can't learn /
# keep failing the same concept, then fix that gap in coaching + graph.
ROOT_CAUSES = (
    "missing_prereq",
    "shallow_pattern",
    "wrong_mental_model",
    "paper_gap",
)
ROOT_CAUSE_CHOICES = [
    {
        "value": "missing_prereq",
        "description": (
            "Learning gap: missing an earlier concept this topic depends on "
            "(not 'doesn't want to retry')."
        ),
    },
    {
        "value": "shallow_pattern",
        "description": (
            "Learning gap: can name terms but cannot run the mechanism; the same "
            "shallow fail keeps repeating."
        ),
    },
    {
        "value": "wrong_mental_model",
        "description": (
            "Learning gap: stable incorrect structure of how pieces connect."
        ),
    },
    {
        "value": "paper_gap",
        "description": (
            "Learning gap: this paper's content never landed in their model."
        ),
    },
]

RetrieveFn = Callable[..., list[dict[str, Any]]]
DecisionFn = Callable[..., dict[str, Any]]
ChatFn = Callable[..., str]
InventoryFn = Callable[..., list[dict[str, Any]]]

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
    payload = json.dumps(session, indent=2, ensure_ascii=False) + "\n"
    # Atomic replace so concurrent readers never see a partial JSON write.
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, path)
    # Durable typed memory (SQLite) — survives restarts / export-import.
    try:
        from backend import tutor_memory

        tutor_memory.upsert_session(session)
    except Exception:  # noqa: BLE001 — JSON session remains source of truth if DB fails
        pass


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
    use_cache: bool = True,
) -> dict[str, Any]:
    """POST /v1/decisions with model gpt-6-luna only + stable prefix / semantic cache."""
    prefix = tutor_cache.decisions_prefix_text()
    if isinstance(input, str):
        full_input: str | list[dict[str, Any]] = prefix + input
        cache_key = f"decisions|{input}|{json.dumps(questions, sort_keys=True)}"
    else:
        # Prepend stable text block as first message content.
        prefixed = list(input)
        if prefixed and isinstance(prefixed[0], dict):
            first = dict(prefixed[0])
            content = first.get("content")
            if isinstance(content, str):
                first["content"] = prefix + content
            elif isinstance(content, list):
                first["content"] = [
                    {"type": "input_text", "text": prefix},
                    *content,
                ]
            else:
                first["content"] = prefix + str(content or "")
            prefixed[0] = first
        else:
            prefixed = [
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": prefix}],
                },
                *prefixed,
            ]
        full_input = prefixed
        cache_key = f"decisions|{json.dumps(input, sort_keys=True, default=str)}|{json.dumps(questions, sort_keys=True)}"

    def _call() -> dict[str, Any]:
        settings = get_settings()
        key = (api_key or settings.openai_api_key or "").strip()
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        payload = {"model": DECISIONS_MODEL, "input": full_input, "questions": questions}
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

    # Exact-key only: semantic near-hits must never reuse another answer's score.
    value, _hit = tutor_cache.cached_call(
        "decisions",
        cache_key,
        _call,
        enabled=use_cache,
        exact_only=True,
    )
    return value


def chat_complete(
    *,
    system: str,
    user: str,
    api_key: str | None = None,
    model: str | None = None,
    temperature: float = 0.2,
    use_cache: bool = True,
) -> str:
    cache_key = f"chat|{system}|{user}|{model or ''}|{temperature}"

    def _call() -> str:
        settings = get_settings()
        key = (api_key or settings.openai_api_key or "").strip()
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        use_model = model or settings.openai_chat_model
        client = OpenAI(api_key=key)
        messages = tutor_cache.chat_messages(system=system, user=user)
        resp = client.chat.completions.create(
            model=use_model,
            temperature=temperature,
            messages=messages,
        )
        return (resp.choices[0].message.content or "").strip()

    value, _hit = tutor_cache.cached_call("chat", cache_key, _call, enabled=use_cache)
    return str(value)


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
        "paper_id": q.get("paper_id"),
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
    paper_id: str | None = None,
    root_cause: str | None = None,
    remediation_focus: str | None = None,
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
            "paper_id": paper_id,
            "topic": topic,
            "question": question,
            "learner_answer": learner_answer,
            "rubric": rubric or "",
            "passed": bool(rating.get("passed")),
            "understanding": rating.get("understanding"),
            "root_cause": root_cause,
            "remediation_focus": remediation_focus,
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
        "paper_id": item.get("paper_id"),
        "topic": item.get("topic"),
        "question": item.get("question"),
        "root_cause": item.get("root_cause"),
        "remediation_focus": item.get("remediation_focus"),
        "coaching": item.get("coaching"),
    }


def _prior_fail_counts(session: dict[str, Any]) -> dict[str, int]:
    """How often each topic has already been diagnosed as a miss (repeat fails)."""
    counts: dict[str, int] = {}
    for d in session.get("root_cause_diagnoses") or []:
        topic = str(d.get("topic") or "").strip().lower()
        if topic:
            counts[topic] = counts.get(topic, 0) + 1
    return counts


def _diagnose_root_causes(
    session: dict[str, Any],
    *,
    ratings: list[dict[str, Any]],
    decision_fn: DecisionFn,
    source: str,
) -> list[dict[str, Any]]:
    """Decisions diagnoses why they can't learn / keep failing a concept.

    Learning gaps only: missing_prereq | shallow_pattern | wrong_mental_model |
    paper_gap. Not UX friction (clicking / repeating). Not surface 'wrong answer'.
    """
    weak = [r for r in ratings if _is_miss(r)]
    if not weak:
        return []

    graph = session.get("mind_map") or {}
    prior_fails = _prior_fail_counts(session)
    prereq_labels = [
        str(n.get("label"))
        for n in (graph.get("nodes") or [])
        if n.get("label") and n.get("kind") != "paper"
    ][:8]
    focus_pool: list[str] = []
    for r in weak:
        t = str(r.get("topic") or "").strip()
        if t and t not in focus_pool:
            focus_pool.append(t)
    for lab in prereq_labels:
        if lab not in focus_pool:
            focus_pool.append(lab)
    for pm in (session.get("mental_model") or {}).get("papers") or []:
        for c in pm.get("concepts") or []:
            lab = str(c.get("label") or "").strip()
            if lab and lab not in focus_pool:
                focus_pool.append(lab)
    if not focus_pool:
        focus_pool = ["foundations"]
    focus_choices = [
        {
            "value": f,
            "description": f"Fix the core learning gap by teaching '{f}' first.",
        }
        for f in focus_pool[:10]
    ]

    questions: list[dict[str, Any]] = []
    # Cap to 5 misses per Decisions call to limit round-trips.
    batch = weak[:5]
    for i, r in enumerate(batch):
        qid = str(r.get("question_id") or f"miss-{i}")
        topic = str(r.get("topic") or "")
        repeats = prior_fails.get(topic.lower(), 0)
        questions.append(
            {
                "type": "choice",
                "name": f"cause_{i}",
                "instructions": (
                    f"Why can't the learner master topic '{topic}' "
                    f"(paper {r.get('paper_id') or 'n/a'})? "
                    f"Prior fails on this topic in-session: {repeats}. "
                    "Diagnose the LEARNING gap (missing prereq, shallow pattern, "
                    "wrong mental model, paper gap). "
                    "Do NOT choose UX motives like 'doesn't like clicking/repeating'. "
                    "Do NOT stop at 'the answer was wrong'."
                ),
                "choices": ROOT_CAUSE_CHOICES,
            }
        )
        questions.append(
            {
                "type": "choice",
                "name": f"focus_{i}",
                "instructions": (
                    f"Which concept should coaching/graph fix FIRST for {qid} "
                    f"so they can finally learn '{topic}'?"
                ),
                "choices": focus_choices,
            }
        )

    evidence = {
        "subject": session.get("subject"),
        "source": source,
        "active_pair": _pair_public(session),
        "graph_growth_areas": (graph.get("growth_areas") or []),
        "prior_fail_counts_by_topic": prior_fails,
        "misses": [
            {
                "question_id": r.get("question_id"),
                "topic": r.get("topic"),
                "paper_id": r.get("paper_id"),
                "passed": r.get("passed"),
                "understanding": r.get("understanding"),
                "prior_fails_on_topic": prior_fails.get(
                    str(r.get("topic") or "").lower(), 0
                ),
                "answer_preview": str(r.get("answer") or "")[:240],
            }
            for r in batch
        ],
    }
    with traced_span(
        "tutor.root_cause",
        trace_name="tutor-root-cause",
        metadata={"session_id": session.get("session_id"), "n": len(batch)},
        tags=["tutor", "decisions", "root-cause"],
        input={"n_misses": len(batch), "source": source},
    ) as span:
        decision = decision_fn(
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "Learning-gap root-cause diagnosis for coaching: for each "
                                "miss, explain why they can't learn or keep failing that "
                                "concept (missing prereq, shallow pattern, wrong mental "
                                "model, paper gap) and pick the remediation concept. "
                                "Not UX friction. Not 'restate the correct answer'."
                            ),
                        },
                        {"type": "input_json", "data": evidence},
                    ],
                }
            ],
            questions=questions,
        )
        by_name = _answers_by_name(decision)
        diagnoses: list[dict[str, Any]] = []
        for i, r in enumerate(batch):
            c_ans = by_name.get(f"cause_{i}") or {}
            f_ans = by_name.get(f"focus_{i}") or {}
            cause = (
                str(c_ans.get("choice"))
                if c_ans.get("type") == "choice" and c_ans.get("choice") is not None
                else "shallow_pattern"
            )
            if cause not in ROOT_CAUSES:
                cause = "shallow_pattern"
            focus = (
                str(f_ans.get("choice"))
                if f_ans.get("type") == "choice" and f_ans.get("choice") is not None
                else str(r.get("topic") or focus_pool[0])
            )
            diagnoses.append(
                {
                    "question_id": r.get("question_id"),
                    "topic": r.get("topic"),
                    "paper_id": r.get("paper_id"),
                    "root_cause": cause,
                    "remediation_focus": focus,
                    "source": source,
                    "diagnosed_at": _utc_now(),
                }
            )
        # Overflow misses beyond the Decisions batch still get a learning-gap
        # label so deferred N+2 / graph remediation never see an unlabeled miss.
        for r in weak[len(batch) :]:
            topic = str(r.get("topic") or "").strip() or focus_pool[0]
            diagnoses.append(
                {
                    "question_id": r.get("question_id"),
                    "topic": r.get("topic"),
                    "paper_id": r.get("paper_id"),
                    "root_cause": "shallow_pattern",
                    "remediation_focus": topic,
                    "source": source,
                    "diagnosed_at": _utc_now(),
                    "fallback": True,
                }
            )
        span.update(output={"diagnoses": diagnoses, "n_fallback": max(0, len(weak) - len(batch))})

    prior = list(session.get("root_cause_diagnoses") or [])
    prior.extend(diagnoses)
    session["root_cause_diagnoses"] = prior[-40:]
    return diagnoses


def _attach_root_causes_to_deferred(
    session: dict[str, Any],
    diagnoses: list[dict[str, Any]],
) -> None:
    by_qid = {
        str(d.get("question_id")): d
        for d in diagnoses
        if d.get("question_id") is not None
    }
    for item in session.get("deferred_corrections") or []:
        d = by_qid.get(str(item.get("question_id")))
        if not d:
            continue
        item["root_cause"] = d.get("root_cause")
        item["remediation_focus"] = d.get("remediation_focus")


def _remediation_topics_from_diagnoses(
    diagnoses: list[dict[str, Any]],
) -> list[str]:
    out: list[str] = []
    for d in diagnoses:
        focus = str(d.get("remediation_focus") or "").strip()
        cause = d.get("root_cause")
        if focus and focus not in out:
            out.append(focus)
        # Missing prereq / wrong model → also surface the original topic after focus.
        topic = str(d.get("topic") or "").strip()
        if cause in {"missing_prereq", "wrong_mental_model"} and topic and topic not in out:
            out.append(topic)
        if cause == "paper_gap" and topic and topic not in out:
            out.append(topic)
        if cause == "shallow_pattern" and topic and topic not in out:
            out.append(f"{topic} mechanisms")
    return out


def _materialize_deferred_coaching(
    session: dict[str, Any],
    *,
    chapter_index: int,
    chat_fn: ChatFn,
) -> list[dict[str, Any]]:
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
                f"{tutor_cache.TUTOR_SYSTEM_CORE} "
                "You coach a learner on a past mistake — revealed two chapters later. "
                "Be clear, specific, and mechanistic. Do not scold. Return plain text."
            )
            user = (
                f"Active pair: {session.get('subject')}\n"
                f"Paper: {item.get('paper_id') or 'n/a'}\n"
                f"Original chapter: {item.get('source_chapter')}\n"
                f"Topic: {item.get('topic')}\n"
                f"Root cause (Decisions): {item.get('root_cause') or 'unknown'}\n"
                f"Remediation focus: {item.get('remediation_focus') or item.get('topic')}\n"
                f"Question: {item.get('question')}\n"
                f"Learner answer then: {item.get('learner_answer') or '(empty)'}\n"
                f"Teacher rubric: {item.get('rubric') or 'n/a'}\n"
                f"Understanding then: {item.get('understanding')}\n\n"
                "Write 2-4 sentences that fix the LEARNING GAP (why they can't learn / "
                "keep failing this concept) — not UX friction, not only the last wrong "
                "sentence: missing prereq → teach the dependency; shallow pattern → "
                "force mechanism/hit-and-trial; wrong mental model → contrast structure; "
                "paper gap → re-ground in that paper's ideas."
            )
            item["coaching"] = chat_fn(system=system, user=user)
            item["revealed"] = True
            item["revealed_at"] = _utc_now()
        span.update(output={"coached": len(due)})

    by_id = {d["id"]: d for d in due if d.get("id")}
    merged = []
    for d in session.get("deferred_corrections") or []:
        merged.append(by_id.get(d.get("id"), d))
    session["deferred_corrections"] = merged
    return [_public_deferred(d) for d in due]


# --- inventory / paper pair --------------------------------------------------


def _meta_title(doc_id: str) -> str | None:
    try:
        path = meta_path_for(doc_id)
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            title = data.get("title")
            return str(title).strip() if title else None
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    return None


def inventory_research_chunks(
    *,
    client: Any | None = None,
    collection: str | None = None,
    scroll_batch: int = 256,
) -> list[dict[str, Any]]:
    """List unique papers (doc_id / title / metadata) in research_chunks_v1."""
    settings = get_settings()
    collection = collection or settings.qdrant_collection
    client = client or get_qdrant_client()
    by_doc: dict[str, dict[str, Any]] = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            limit=scroll_batch,
            offset=offset,
            with_payload=["doc_id", "title", "topics", "paper_type", "chunk_strategy_id"],
            with_vectors=False,
        )
        for pt in points or []:
            payload = pt.payload or {}
            doc_id = payload.get("doc_id")
            if not doc_id:
                continue
            doc_id = str(doc_id)
            entry = by_doc.get(doc_id)
            if entry is None:
                title = payload.get("title") or _meta_title(doc_id) or doc_id
                by_doc[doc_id] = {
                    "doc_id": doc_id,
                    "title": str(title),
                    "topics": list(payload.get("topics") or []),
                    "paper_type": payload.get("paper_type"),
                    "chunk_count": 1,
                }
            else:
                entry["chunk_count"] = int(entry.get("chunk_count") or 0) + 1
                if not entry.get("title") and payload.get("title"):
                    entry["title"] = str(payload["title"])
                topics = set(entry.get("topics") or [])
                for t in payload.get("topics") or []:
                    topics.add(t)
                entry["topics"] = sorted(topics)
        if offset is None:
            break
    papers = sorted(by_doc.values(), key=lambda p: p["doc_id"])
    return papers


def inventory_from_meta_dir() -> list[dict[str, Any]]:
    """Offline/fallback inventory from ``data/meta/*.json`` (tests / no Qdrant)."""
    papers: list[dict[str, Any]] = []
    if not META_DIR.is_dir():
        return papers
    for path in sorted(META_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        doc_id = data.get("doc_id")
        if not doc_id:
            continue
        papers.append(
            {
                "doc_id": str(doc_id),
                "title": str(data.get("title") or doc_id),
                "topics": list(data.get("topics") or []),
                "paper_type": data.get("paper_type"),
                "chunk_count": None,
            }
        )
    return papers


def list_inventory(*, inventory_fn: InventoryFn | None = None) -> list[dict[str, Any]]:
    if inventory_fn is not None:
        return list(inventory_fn())
    try:
        papers = inventory_research_chunks()
        if papers:
            return papers
    except Exception:  # noqa: BLE001 — fall back to local meta
        pass
    return inventory_from_meta_dir()


def _gate_float(session: dict[str, Any]) -> float:
    return float(session.get("mastery_gate") or MASTERY_GATES[0])


def _paper_record(session: dict[str, Any], doc_id: str) -> dict[str, Any]:
    papers = session.setdefault("papers", {})
    if doc_id not in papers:
        papers[doc_id] = {
            "doc_id": doc_id,
            "title": doc_id,
            "mastery": 0.0,
            "cleared_gates": [],
            "status": "pending",
        }
    return papers[doc_id]


def _eligible_papers(session: dict[str, Any]) -> list[dict[str, Any]]:
    gate = _gate_float(session)
    inventory = list(session.get("inventory") or [])
    eligible = []
    for p in inventory:
        doc_id = str(p["doc_id"])
        rec = _paper_record(session, doc_id)
        rec.setdefault("title", p.get("title") or doc_id)
        mastery = float(rec.get("mastery") or 0.0)
        cleared = {float(g) for g in (rec.get("cleared_gates") or [])}
        if mastery + 1e-9 < gate and gate not in cleared:
            eligible.append({**p, "mastery": mastery})
    return eligible


def pick_paper_pair(
    session: dict[str, Any],
    *,
    rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    """Pick 2 random papers not yet at the active mastery gate."""
    rng = rng or random.Random()
    eligible = _eligible_papers(session)
    if len(eligible) < 2:
        # Raise gate if corpus cleared current gate and a higher gate exists.
        raised = _maybe_raise_gate(session)
        if raised:
            eligible = _eligible_papers(session)
    if len(eligible) < 1:
        raise RuntimeError("no papers available in inventory for tutoring")
    if len(eligible) == 1:
        # Prefer a true pair: last under-gate paper + a cleared/other inventory
        # paper for contrast revisit (plan is always two papers when possible).
        alone = eligible[0]
        inventory = list(session.get("inventory") or [])
        others = [p for p in inventory if p.get("doc_id") and p["doc_id"] != alone["doc_id"]]
        if others:
            chosen = [alone, rng.choice(others)]
        else:
            chosen = eligible
    else:
        chosen = rng.sample(eligible, 2)
    for p in chosen:
        rec = _paper_record(session, p["doc_id"])
        rec["title"] = p.get("title") or rec.get("title") or p["doc_id"]
        rec["status"] = "active"
        rec["topics"] = list(p.get("topics") or [])
    # Mark non-chosen previously-active as pending/cleared as appropriate.
    active_ids = {p["doc_id"] for p in chosen}
    for doc_id, rec in (session.get("papers") or {}).items():
        if doc_id not in active_ids and rec.get("status") == "active":
            gate = _gate_float(session)
            if float(rec.get("mastery") or 0) + 1e-9 >= gate:
                rec["status"] = "cleared"
            else:
                rec["status"] = "pending"
    session["active_pair"] = [p["doc_id"] for p in chosen]
    titles = [(_paper_record(session, d).get("title") or d) for d in session["active_pair"]]
    session["subject"] = " · ".join(titles)
    pair_hist = list(session.get("pair_history") or [])
    pair_hist.append(
        {
            "doc_ids": list(session["active_pair"]),
            "gate": _gate_float(session),
            "started_at": _utc_now(),
        }
    )
    session["pair_history"] = pair_hist
    return chosen


def _maybe_raise_gate(session: dict[str, Any]) -> bool:
    """If every inventory paper cleared the current gate, raise to the next."""
    gate = _gate_float(session)
    inventory = list(session.get("inventory") or [])
    if not inventory:
        return False
    all_cleared = True
    for p in inventory:
        rec = _paper_record(session, str(p["doc_id"]))
        mastery = float(rec.get("mastery") or 0)
        cleared = {float(g) for g in (rec.get("cleared_gates") or [])}
        if mastery + 1e-9 < gate and gate not in cleared:
            all_cleared = False
            break
    if not all_cleared:
        return False
    idx = next((i for i, g in enumerate(MASTERY_GATES) if abs(g - gate) < 1e-9), None)
    if idx is None or idx >= len(MASTERY_GATES) - 1:
        session["mastery_gate"] = gate
        session["gates_complete"] = True
        return False
    new_gate = MASTERY_GATES[idx + 1]
    session["mastery_gate"] = new_gate
    session["gate_raised_at"] = _utc_now()
    # Papers below the new gate become eligible again (deepen).
    for rec in (session.get("papers") or {}).values():
        if float(rec.get("mastery") or 0) + 1e-9 < new_gate:
            rec["status"] = "pending"
    return True


def _sync_paper_mastery_from_graph(session: dict[str, Any]) -> None:
    graph = session.get("mind_map") or {}
    graph = mind_graph_svc.recompute_paper_mastery(graph)
    session["mind_map"] = graph
    for doc_id in session.get("active_pair") or []:
        rec = _paper_record(session, doc_id)
        rec["mastery"] = mind_graph_svc.paper_mastery_pct(graph, doc_id)


def _pair_public(session: dict[str, Any]) -> dict[str, Any]:
    gate = _gate_float(session)
    papers = []
    for doc_id in session.get("active_pair") or []:
        rec = _paper_record(session, doc_id)
        papers.append(
            {
                "doc_id": doc_id,
                "title": rec.get("title") or doc_id,
                "mastery": float(rec.get("mastery") or 0),
                "mastery_pct": round(float(rec.get("mastery") or 0) * 100, 1),
                "gate": gate,
                "cleared_gate": float(rec.get("mastery") or 0) + 1e-9 >= gate,
                "status": rec.get("status"),
            }
        )
    return {
        "gate": gate,
        "gate_pct": round(gate * 100, 1),
        "papers": papers,
        "gates_complete": bool(session.get("gates_complete")),
    }


def _check_pair_gate_and_maybe_rotate(
    session: dict[str, Any],
    *,
    rng: random.Random | None = None,
    decision_fn: DecisionFn | None = None,
    retrieve_fn: RetrieveFn | None = None,
    auto_start_next: bool = False,
) -> dict[str, Any]:
    """If both active papers ≥ gate, mark cleared and optionally start next pair."""
    gate = _gate_float(session)
    pair = list(session.get("active_pair") or [])
    if len(pair) < 1:
        return {"pair_cleared": False}
    cleared = True
    for doc_id in pair:
        rec = _paper_record(session, doc_id)
        mastery = float(rec.get("mastery") or 0)
        if mastery + 1e-9 >= gate:
            cleared_gates = list(rec.get("cleared_gates") or [])
            if gate not in {float(g) for g in cleared_gates}:
                cleared_gates.append(gate)
                rec["cleared_gates"] = cleared_gates
            rec["status"] = "cleared"
        else:
            cleared = False
    result: dict[str, Any] = {"pair_cleared": cleared, "gate": gate}
    if not cleared:
        return result
    session["phase"] = "pair_complete"
    result["next_pair_ready"] = True
    if auto_start_next and decision_fn is not None and retrieve_fn is not None:
        session = _begin_next_pair(
            session, rng=rng, decision_fn=decision_fn, retrieve_fn=retrieve_fn
        )
        result["rotated"] = True
        result["active_pair"] = list(session.get("active_pair") or [])
    return result


def _begin_next_pair(
    session: dict[str, Any],
    *,
    rng: random.Random | None = None,
    decision_fn: DecisionFn,
    retrieve_fn: RetrieveFn,
    n_questions: int = DEFAULT_DIAGNOSTIC_N,
) -> dict[str, Any]:
    # Archive unrevealed N+2 items from the prior pair so they cannot fire on the
    # new pair's early chapters (absolute reveal_at_chapter would mis-align).
    prior_deferred = list(session.get("deferred_corrections") or [])
    if prior_deferred:
        archive = list(session.get("deferred_archive") or [])
        for item in prior_deferred:
            if item.get("revealed"):
                continue
            archived = dict(item)
            archived["archived_at_pair_rotate"] = True
            archived["archived_at"] = _utc_now()
            archive.append(archived)
        session["deferred_archive"] = archive[-80:]
    session["deferred_corrections"] = []

    pair = pick_paper_pair(session, rng=rng)
    mental = _build_mental_model(
        session, papers=pair, retrieve_fn=retrieve_fn, decision_fn=decision_fn
    )
    session["mental_model"] = mental
    session["mind_map"] = _seed_graph_from_mental_model(session, mental)
    questions = _generate_diagnostic_questions(
        session,
        papers=pair,
        mental=mental,
        n_questions=n_questions,
        decision_fn=decision_fn,
    )
    session["diagnostic"] = {"questions": questions, "cursor": 0, "ratings": []}
    session["chapter"] = None
    session["test"] = None
    session["next_chapter"] = None
    session["chapter_index"] = 0
    session["phase"] = "diagnostic"
    return session


# --- mental model / diagnostic (Decisions-structured; no Chat) ----------------


_DIAG_PROMPT_TEMPLATES = (
    (
        "mechanism",
        "Reason step-by-step about {topic} in {title}: what mechanism it uses, "
        "why it exists, and one failure mode.",
        "Look for causal mechanism + failure mode, not buzzwords.",
    ),
    (
        "tradeoff",
        "Compare alternatives around {topic} in {title}: when would you choose it, "
        "and what trade-off do you accept?",
        "Reward explicit trade-offs and conditions of use.",
    ),
    (
        "structure",
        "Explain how {topic} fits the overall structure of {title}: what it depends on "
        "and what depends on it.",
        "Reward prereq/dependency reasoning.",
    ),
    (
        "howto",
        "Walk through applying {topic} from {title} as a hit-and-trial: first attempt, "
        "what could go wrong, how you would adjust.",
        "Reward exploratory / hit-and-trial reasoning.",
    ),
)


def _candidate_concepts_from_hits(
    *,
    title: str,
    paper: dict[str, Any],
    hits: list[dict[str, Any]],
    max_n: int = 10,
) -> list[str]:
    """Heuristic concept candidates from metadata + excerpts (no LLM)."""
    seen: list[str] = []

    def _add(label: str | None) -> None:
        if not label:
            return
        lab = re.sub(r"\s+", " ", str(label)).strip(" .:;-")
        if len(lab) < 3 or len(lab) > 64:
            return
        low = lab.lower()
        if low in {s.lower() for s in seen}:
            return
        seen.append(lab)

    for t in paper.get("topics") or []:
        _add(str(t))
    _add(f"{title} foundations")
    _add(f"{title} method")
    _add(f"{title} results")
    for h in hits:
        payload = h.get("payload") if isinstance(h.get("payload"), dict) else {}
        for t in payload.get("topics") or h.get("topics") or []:
            _add(str(t))
        text = _hit_text(h)
        # Pull Title Case / CamelPhrase-ish tokens from the first lines.
        for m in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\b", text[:1200]):
            _add(m.group(1))
        for m in re.finditer(
            r"\b((?:multi-head|self|cross)[\s-]attention|softmax|transformer|"
            r"retrieval|encoder|decoder|embedding|attention)\b",
            text[:2000],
            flags=re.I,
        ):
            _add(m.group(1).lower())
        if len(seen) >= max_n:
            break
    while len(seen) < 4:
        _add(f"{title} concept-{len(seen) + 1}")
    return seen[:max_n]


def _build_mental_model(
    session: dict[str, Any],
    *,
    papers: list[dict[str, Any]],
    retrieve_fn: RetrieveFn,
    decision_fn: DecisionFn,
) -> dict[str, Any]:
    """Retrieve chunks; Decisions picks concept structure (no Chat)."""
    paper_models: list[dict[str, Any]] = []
    with traced_span(
        "tutor.mental_model",
        trace_name="tutor-mental-model",
        metadata={"session_id": session.get("session_id"), "n_papers": len(papers)},
        tags=["tutor", "decisions", "mental-model"],
        input={"papers": [p["doc_id"] for p in papers]},
    ) as span:
        for paper in papers:
            doc_id = paper["doc_id"]
            title = paper.get("title") or doc_id
            cache_key = f"retrieve|mental|{doc_id}|key concepts structure overview"

            def _retrieve(doc_id: str = doc_id) -> list[dict[str, Any]]:
                return retrieve_fn(
                    f"key concepts, structure, and contributions of {title}",
                    k=int(session.get("retrieve_k") or 8),
                    doc_id=doc_id,
                )

            hits, _ = tutor_cache.cached_call(
                "retrieve",
                cache_key,
                _retrieve,
            )
            contexts = _contexts_blob(hits, max_chars=5_000)
            candidates = _candidate_concepts_from_hits(
                title=title, paper=paper, hits=hits, max_n=10
            )
            cand_choices = [
                {"value": c, "description": f"Include concept '{c}' in the mental model."}
                for c in candidates
            ]
            questions: list[dict[str, Any]] = []
            # Pick 5 concept slots from the candidate pool.
            for i in range(5):
                questions.append(
                    {
                        "type": "choice",
                        "name": f"concept_{i}",
                        "instructions": (
                            f"Pick the #{i + 1} most important concept for a learner "
                            f"mental model of '{title}'. Prefer distinct concepts."
                        ),
                        "choices": cand_choices,
                    }
                )
                questions.append(
                    {
                        "type": "choice",
                        "name": f"kind_{i}",
                        "instructions": f"What kind is concept slot #{i + 1}?",
                        "choices": [
                            {"value": "concept", "description": "Core concept / idea."},
                            {"value": "method", "description": "Method / algorithm / technique."},
                            {"value": "result", "description": "Empirical or theoretical result."},
                        ],
                    }
                )
            # Edge relations for consecutive slots 0→1, 1→2, 2→3.
            for i in range(3):
                questions.append(
                    {
                        "type": "choice",
                        "name": f"edge_{i}",
                        "instructions": (
                            f"How should concept slot #{i + 1} relate to slot #{i + 2}?"
                        ),
                        "choices": [
                            {"value": "prereq", "description": "Earlier is prerequisite."},
                            {"value": "related", "description": "Related / associated."},
                            {"value": "mastery", "description": "Mastery transfers."},
                            {"value": "none", "description": "No useful link."},
                        ],
                    }
                )
            questions.append(
                {
                    "type": "choice",
                    "name": "structure_focus",
                    "instructions": "Which structural spine best describes this paper?",
                    "choices": [
                        {
                            "value": "problem-method-result",
                            "description": "Problem → method → results.",
                        },
                        {
                            "value": "architecture-training-eval",
                            "description": "Architecture → training → evaluation.",
                        },
                        {
                            "value": "retrieve-reason-generate",
                            "description": "Retrieve → reason → generate.",
                        },
                        {
                            "value": "background-contribution-impact",
                            "description": "Background → contribution → impact.",
                        },
                    ],
                }
            )

            evidence = (
                f"Build a structured mental model for paper '{title}' ({doc_id}). "
                "Use only concepts grounded in the excerpts / candidates.\n\n"
                f"Candidates: {candidates}\n\n"
                f"Context excerpts:\n{contexts or '(no hits)'}"
            )
            decision = decision_fn(input=evidence, questions=questions)
            by_name = _answers_by_name(decision)
            # Keep slot indices stable so edge_i always maps slot i → i+1
            # (even when duplicates are skipped and later back-filled).
            slot_labels: list[str | None] = [None] * 5
            slot_kinds: list[str] = ["concept"] * 5
            seen_labels: set[str] = set()
            for i in range(5):
                ans = by_name.get(f"concept_{i}") or {}
                label = (
                    str(ans.get("choice"))
                    if ans.get("type") == "choice" and ans.get("choice") is not None
                    else candidates[min(i, len(candidates) - 1)]
                )
                if label.lower() in seen_labels:
                    continue
                kind_ans = by_name.get(f"kind_{i}") or {}
                kind = (
                    str(kind_ans.get("choice"))
                    if kind_ans.get("type") == "choice" and kind_ans.get("choice") is not None
                    else "concept"
                )
                if kind not in {"concept", "method", "result"}:
                    kind = "concept"
                slot_labels[i] = label
                slot_kinds[i] = kind
                seen_labels.add(label.lower())
            # Back-fill empty slots without shifting existing indices.
            for i in range(5):
                if slot_labels[i] is not None:
                    continue
                filler = None
                for c in candidates:
                    if c.lower() not in seen_labels:
                        filler = c
                        break
                if filler is None:
                    filler = f"{title} concept-{i + 1}"
                slot_labels[i] = filler
                slot_kinds[i] = "concept"
                seen_labels.add(filler.lower())

            concepts = [
                {"label": slot_labels[i], "kind": slot_kinds[i], "blurb": ""}
                for i in range(5)
                if slot_labels[i]
            ]
            labels_ordered = [str(x) for x in slot_labels if x]

            edges: list[dict[str, Any]] = []
            for i in range(3):
                src = slot_labels[i]
                tgt = slot_labels[i + 1]
                if not src or not tgt:
                    continue
                ans = by_name.get(f"edge_{i}") or {}
                rel = (
                    str(ans.get("choice"))
                    if ans.get("type") == "choice" and ans.get("choice") is not None
                    else "related"
                )
                if rel == "none":
                    continue
                if rel not in mind_graph_svc.EDGE_RELS:
                    rel = "related"
                edges.append(
                    {
                        "source": src,
                        "target": tgt,
                        "rel": rel,
                    }
                )

            struct_ans = by_name.get("structure_focus") or {}
            structure_focus = (
                str(struct_ans.get("choice"))
                if struct_ans.get("type") == "choice" and struct_ans.get("choice") is not None
                else "problem-method-result"
            )
            structure = [s.strip() for s in structure_focus.split("-") if s.strip()]
            # Compact structured summary (not Chat prose).
            summary = (
                f"{title}: mental model via {', '.join(c['label'] for c in concepts[:4])} "
                f"(spine: {structure_focus})."
            )
            paper_models.append(
                {
                    "doc_id": doc_id,
                    "title": title,
                    "summary": summary,
                    "concepts": concepts[:7],
                    "structure": structure,
                    "edges": edges,
                    "chunk_ids": [h.get("chunk_id") for h in hits],
                    "source": "decisions",
                }
            )
        span.update(output={"papers": [p["doc_id"] for p in paper_models]})
    return {"papers": paper_models, "built_at": _utc_now()}


def _seed_graph_from_mental_model(
    session: dict[str, Any],
    mental: dict[str, Any],
    *,
    replace: bool = False,
) -> dict[str, Any]:
    """Seed (or merge) mental-model nodes into the session knowledge graph.

    Default **merges** into the existing mind map so prior-pair concepts, prereq
    edges, and mastery survive pair rotation / gate revisit. Pass ``replace=True``
    only for a cold start.
    """
    if replace or not (session.get("mind_map") or {}).get("nodes"):
        graph = mind_graph_svc.empty_graph(session.get("subject"))
    else:
        graph = mind_graph_svc.ensure_graph(
            session.get("mind_map"), subject=session.get("subject")
        )
    for pm in mental.get("papers") or []:
        doc_id = pm.get("doc_id")
        # Paper hub node — preserve any prior hub mastery if revisiting.
        graph = mind_graph_svc.upsert_node(
            graph,
            label=str(pm.get("title") or doc_id),
            understanding=0.0,
            source="mental_model",
            kind="paper",
            paper_id=doc_id,
            preserve_mastery=True,
        )
        labels = []
        for c in pm.get("concepts") or []:
            label = str(c.get("label") or "").strip()
            if not label:
                continue
            graph = mind_graph_svc.upsert_node(
                graph,
                label=label,
                understanding=0.0,
                source="mental_model",
                kind=str(c.get("kind") or "concept"),
                paper_id=doc_id,
                preserve_mastery=True,
            )
            labels.append(label)
            graph = mind_graph_svc.upsert_edge(
                graph,
                source_label=str(pm.get("title") or doc_id),
                target_label=label,
                rel="related",
                weight=0.4,
                paper_id=doc_id,
            )
        if len(labels) >= 2:
            graph = mind_graph_svc.seed_chain_edges(graph, labels, paper_id=doc_id)
        for e in pm.get("edges") or []:
            if not isinstance(e, dict):
                continue
            src = str(e.get("source") or "").strip()
            tgt = str(e.get("target") or "").strip()
            rel = str(e.get("rel") or "related")
            if src and tgt:
                graph = mind_graph_svc.upsert_edge(
                    graph,
                    source_label=src,
                    target_label=tgt,
                    rel=rel if rel in mind_graph_svc.EDGE_RELS else "related",
                    weight=0.55,
                    paper_id=doc_id,
                )
    return mind_graph_svc.recompute_paper_mastery(graph)


def _generate_diagnostic_questions(
    session: dict[str, Any],
    *,
    papers: list[dict[str, Any]],
    mental: dict[str, Any],
    n_questions: int,
    decision_fn: DecisionFn,
) -> list[dict[str, Any]]:
    """Structured diagnostic Qs via Decisions + templates (no Chat)."""
    n_questions = max(2, min(int(n_questions), 10))
    if len(papers) >= 2:
        n_a = n_questions // 2
        n_b = n_questions - n_a
        per = [n_a, n_b]
    else:
        per = [n_questions]

    mental_by_id = {p.get("doc_id"): p for p in (mental.get("papers") or [])}
    questions: list[dict[str, Any]] = []
    template_choices = [
        {
            "value": tid,
            "description": f"Use the '{tid}' diagnostic template (reasoning-weighted).",
        }
        for tid, _prompt, _rubric in _DIAG_PROMPT_TEMPLATES
    ]
    template_by_id = {t[0]: t for t in _DIAG_PROMPT_TEMPLATES}

    for paper, count in zip(papers, per):
        doc_id = paper["doc_id"]
        title = paper.get("title") or doc_id
        mm = mental_by_id.get(doc_id) or {}
        concepts = [c.get("label") for c in (mm.get("concepts") or []) if c.get("label")]
        if not concepts:
            concepts = list(paper.get("topics") or []) or [f"{title}-core"]
        topic_choices = [
            {"value": str(c), "description": f"Probe understanding of '{c}'."}
            for c in concepts
        ]
        dq: list[dict[str, Any]] = []
        for i in range(count):
            dq.append(
                {
                    "type": "choice",
                    "name": f"topic_{i}",
                    "instructions": (
                        f"Pick diagnostic topic #{i + 1} for paper '{title}'. "
                        "Prefer distinct topics across slots."
                    ),
                    "choices": topic_choices,
                }
            )
            dq.append(
                {
                    "type": "choice",
                    "name": f"template_{i}",
                    "instructions": (
                        f"Pick the diagnostic prompt template for slot #{i + 1}."
                    ),
                    "choices": template_choices,
                }
            )
        evidence = (
            f"Plan {count} diagnostic questions for '{title}' ({doc_id}). "
            "No hints in prompts. Prefer topics where shallow answers are likely.\n"
            f"Mental-model summary: {mm.get('summary') or 'n/a'}\n"
            f"Concepts: {concepts}"
        )
        decision = decision_fn(input=evidence, questions=dq)
        by_name = _answers_by_name(decision)
        used_topics: set[str] = set()
        for i in range(count):
            t_ans = by_name.get(f"topic_{i}") or {}
            topic = (
                str(t_ans.get("choice"))
                if t_ans.get("type") == "choice" and t_ans.get("choice") is not None
                else concepts[i % len(concepts)]
            )
            if topic.lower() in used_topics:
                for c in concepts:
                    if c.lower() not in used_topics:
                        topic = c
                        break
            used_topics.add(topic.lower())
            tmpl_ans = by_name.get(f"template_{i}") or {}
            tmpl_id = (
                str(tmpl_ans.get("choice"))
                if tmpl_ans.get("type") == "choice" and tmpl_ans.get("choice") is not None
                else _DIAG_PROMPT_TEMPLATES[i % len(_DIAG_PROMPT_TEMPLATES)][0]
            )
            tmpl = template_by_id.get(tmpl_id) or _DIAG_PROMPT_TEMPLATES[0]
            _tid, prompt_tmpl, rubric = tmpl
            questions.append(
                {
                    "question_id": f"diag-{len(questions) + 1}",
                    "paper_id": doc_id,
                    "topic": topic,
                    "prompt": prompt_tmpl.format(topic=topic, title=title),
                    "rubric": rubric,
                    "template_id": _tid,
                }
            )
    return questions[:n_questions]


# --- pipeline entry ----------------------------------------------------------


def start_tutor(
    *,
    k: int = 8,
    n_questions: int = DEFAULT_DIAGNOSTIC_N,
    retrieve_fn: RetrieveFn | None = None,
    decision_fn: DecisionFn | None = None,
    chat_fn: ChatFn | None = None,
    inventory_fn: InventoryFn | None = None,
    rng: random.Random | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Inventory → pick 2 papers → mental model → diagnostic first question."""
    _ = chat_fn  # Chat unused at start — Decisions builds mental model + diagnostic Qs
    settings = get_settings()
    retrieve_impl = retrieve_fn or retrieve
    decide = decision_fn or create_decision
    rng = rng or random.Random(seed)

    with traced_span(
        "tutor.start",
        trace_name="tutor-start",
        metadata={"k": k, "n_questions": n_questions},
        tags=["tutor", "start"],
        input={"n_questions": n_questions},
    ) as span:
        inventory = list_inventory(inventory_fn=inventory_fn)
        if len(inventory) < 1:
            raise RuntimeError("research_chunks_v1 inventory is empty")

        session_id = uuid.uuid4().hex
        session: dict[str, Any] = {
            "session_id": session_id,
            "phase": "boot",
            "mastery_gate": MASTERY_GATES[0],
            "inventory": inventory,
            "papers": {
                p["doc_id"]: {
                    "doc_id": p["doc_id"],
                    "title": p.get("title") or p["doc_id"],
                    "mastery": 0.0,
                    "cleared_gates": [],
                    "status": "pending",
                    "topics": list(p.get("topics") or []),
                }
                for p in inventory
            },
            "active_pair": [],
            "pair_history": [],
            "subject": "",
            "doc_id": None,
            "topics": [],
            "chapter_index": 0,
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "retrieve_k": k,
            "mental_model": None,
            "diagnostic": {"questions": [], "cursor": 0, "ratings": []},
            "mind_map": mind_graph_svc.empty_graph(),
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
        pair = pick_paper_pair(session, rng=rng)
        mental = _build_mental_model(
            session, papers=pair, retrieve_fn=retrieve_impl, decision_fn=decide
        )
        session["mental_model"] = mental
        session["mind_map"] = _seed_graph_from_mental_model(session, mental)
        questions = _generate_diagnostic_questions(
            session,
            papers=pair,
            mental=mental,
            n_questions=n_questions,
            decision_fn=decide,
        )
        session["diagnostic"] = {"questions": questions, "cursor": 0, "ratings": []}
        session["phase"] = "diagnostic"
        # Convenience: primary doc_id for retrieve filters when chapter is paper-scoped.
        session["doc_id"] = pair[0]["doc_id"] if pair else None
        save_session(session)
        span.update(
            output={
                "session_id": session_id,
                "inventory_n": len(inventory),
                "active_pair": session["active_pair"],
                "n_questions": len(questions),
                "gate": session["mastery_gate"],
            }
        )

    first = questions[0]
    return {
        "session_id": session_id,
        "phase": "diagnostic",
        "subject": session["subject"],
        "chapter_index": 0,
        "inventory_count": len(inventory),
        "active_pair": _pair_public(session),
        "mental_model": {
            "papers": [
                {
                    "doc_id": p.get("doc_id"),
                    "title": p.get("title"),
                    "summary": p.get("summary"),
                    "concepts": [c.get("label") for c in (p.get("concepts") or [])],
                }
                for p in (mental.get("papers") or [])
            ]
        },
        "mind_map": mind_graph_svc.public_graph(session.get("mind_map")),
        "question": _public_question(first, index=0, total=len(questions)),
        "done": False,
    }


def start_diagnostic(
    *,
    subject: str | None = None,
    doc_id: str | None = None,
    topics: list[str] | None = None,
    k: int = 8,
    n_questions: int = DEFAULT_DIAGNOSTIC_N,
    retrieve_fn: RetrieveFn | None = None,
    decision_fn: DecisionFn | None = None,
    chat_fn: ChatFn | None = None,
    inventory_fn: InventoryFn | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Backward-compatible entry — ignores subject/doc_id; runs paper-pair start."""
    _ = subject
    _ = doc_id
    _ = topics
    return start_tutor(
        k=k,
        n_questions=n_questions,
        retrieve_fn=retrieve_fn,
        decision_fn=decision_fn,
        chat_fn=chat_fn,
        inventory_fn=inventory_fn,
        seed=seed,
    )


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
            f"Active pair: {session.get('subject')}\n"
            f"Paper: {q.get('paper_id') or 'n/a'}\n"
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
            "paper_id": q.get("paper_id"),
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
            paper_id=q.get("paper_id"),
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
        _sync_paper_mastery_from_graph(session)
    else:
        nq = questions[diag["cursor"]]
        next_question = _public_question(
            nq, index=diag["cursor"], total=len(questions)
        )

    save_session(session)
    return {
        "session_id": session_id,
        "phase": session["phase"],
        "chapter_index": session.get("chapter_index", 0),
        "scored": {
            "question_id": q["question_id"],
            "paper_id": q.get("paper_id"),
            "passed": rating["passed"],
            "understanding": rating["understanding"],
        },
        "done": done,
        "question": next_question,
        "active_pair": _pair_public(session),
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
    """Root-cause diagnose → graph update → chapter topics from remediation focus."""
    ratings = list(session["diagnostic"]["ratings"])
    topics_seen = []
    for r in ratings:
        t = str(r.get("topic") or "").strip()
        if t and t not in topics_seen:
            topics_seen.append(t)

    # Root-cause BEFORE chapter content: do not only treat surface wrong answers.
    diagnoses = _diagnose_root_causes(
        session, ratings=ratings, decision_fn=decision_fn, source="diagnostic"
    )
    _attach_root_causes_to_deferred(session, diagnoses)
    remediation = _remediation_topics_from_diagnoses(diagnoses)

    with traced_span(
        "tutor.mind_map",
        trace_name="tutor-mind-map",
        metadata={"session_id": session["session_id"]},
        tags=["tutor", "decisions", "mind-graph"],
        input={"n_ratings": len(ratings), "n_root_causes": len(diagnoses)},
    ) as span:
        graph = mind_graph_svc.decisions_update_graph(
            session.get("mind_map"),
            subject=session.get("subject") or "active pair",
            ratings=ratings,
            decision_fn=decision_fn,
            source="diagnostic",
        )
        # Plan hard rule: fix the named learning gap in the graph (prereq /
        # wrong model / paper_gap re-seed), not only chapter topic strings.
        graph = mind_graph_svc.apply_root_cause_diagnoses(
            graph,
            diagnoses,
            mental_model=session.get("mental_model"),
        )
        session["mind_map"] = graph

        candidates = list(remediation) + list(topics_seen)
        for pm in (session.get("mental_model") or {}).get("papers") or []:
            for c in pm.get("concepts") or []:
                lab = str(c.get("label") or "").strip()
                if lab and lab not in candidates:
                    candidates.append(lab)
        fillers = [
            f"{session.get('subject')} foundations",
            f"{session.get('subject')} core mechanisms",
            f"{session.get('subject')} practical usage",
            f"{session.get('subject')} pitfalls",
            f"{session.get('subject')} advanced ideas",
        ]
        for f in fillers:
            if f not in candidates:
                candidates.append(f)
            if len(candidates) >= 12:
                break

        growth_area = (graph.get("growth_areas") or [None])[0] or "balanced_review"
        chapter_topics: list[str] = []
        # Prefer Decisions remediation foci from root-cause diagnoses.
        for t in remediation:
            if t and t not in chapter_topics:
                chapter_topics.append(t)
            if len(chapter_topics) >= CHAPTER_TOPIC_COUNT:
                break
        if growth_area != "balanced_review" and growth_area not in chapter_topics:
            chapter_topics.append(growth_area)
        for n in graph.get("nodes") or []:
            t = str(n.get("label") or "")
            if n.get("status") == "gap" and t and t not in chapter_topics and n.get("kind") != "paper":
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
            chapter_topics.append(f"pair topic {len(chapter_topics) + 1}")

        # Attach paper_id hints for chapter topics from mental model / ratings.
        topic_papers: dict[str, str | None] = {}
        for r in ratings:
            if r.get("topic") and r.get("paper_id"):
                topic_papers[str(r["topic"])] = r.get("paper_id")
        for d in diagnoses:
            if d.get("remediation_focus") and d.get("paper_id"):
                topic_papers.setdefault(str(d["remediation_focus"]), d.get("paper_id"))
        for pm in (session.get("mental_model") or {}).get("papers") or []:
            for c in pm.get("concepts") or []:
                if c.get("label"):
                    topic_papers.setdefault(str(c["label"]), pm.get("doc_id"))

        idx = int(session.get("chapter_index") or 1)
        session["chapter"] = {
            "index": idx,
            "topics": chapter_topics,
            "topic_papers": {
                t: topic_papers.get(t) or (session.get("active_pair") or [None])[0]
                for t in chapter_topics
            },
            "root_causes": diagnoses,
            "title": None,
            "sections": None,
            "generated": False,
            "demos": [],
        }
        span.update(
            output={
                "growth_area": growth_area,
                "chapter_topics": chapter_topics,
                "root_causes": [d.get("root_cause") for d in diagnoses],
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
    topic_papers = dict(chapter.get("topic_papers") or {})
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
            paper_id = topic_papers.get(topic)
            if not paper_id and session.get("active_pair"):
                paper_id = session["active_pair"][i % len(session["active_pair"])]
            cache_key = f"retrieve|chapter|{paper_id}|{session.get('subject')}|{topic}"

            def _retrieve(
                topic: str = topic, paper_id: str | None = paper_id
            ) -> list[dict[str, Any]]:
                return retrieve_impl(
                    f"{session.get('subject')}: {topic}",
                    k=int(session.get("retrieve_k") or 6),
                    doc_id=paper_id,
                )

            hits, _ = tutor_cache.cached_call("retrieve", cache_key, _retrieve)
            contexts = _contexts_blob(hits, max_chars=6_000)
            # Attach learning-gap diagnoses for this topic so prose repairs the
            # core gap (prereq / wrong model / shallow / paper), not just the label.
            topic_causes = [
                d
                for d in (chapter.get("root_causes") or [])
                if isinstance(d, dict)
                and (
                    str(d.get("remediation_focus") or "").strip() == topic
                    or str(d.get("topic") or "").strip() == topic
                    or (
                        str(d.get("root_cause") or "") == "shallow_pattern"
                        and topic.startswith(str(d.get("topic") or ""))
                    )
                )
            ]
            cause_block = ""
            if topic_causes:
                lines = []
                for d in topic_causes[:3]:
                    lines.append(
                        f"- root_cause={d.get('root_cause')}; "
                        f"failed_topic={d.get('topic')}; "
                        f"remediation_focus={d.get('remediation_focus')}"
                    )
                cause_block = (
                    "Learning-gap diagnosis (fix this core gap — not UX friction):\n"
                    + "\n".join(lines)
                    + "\n"
                    "If missing_prereq: teach the remediation_focus first, then bridge to the failed topic.\n"
                    "If wrong_mental_model: contrast the incorrect structure vs the right one.\n"
                    "If shallow_pattern: force causal / hit-and-trial mechanism drills.\n"
                    "If paper_gap: re-ground definitions from the excerpts for that paper.\n"
                )
            system = (
                f"{tutor_cache.TUTOR_SYSTEM_CORE} "
                "You are a concise technical tutor. Write chapter content grounded "
                "in the provided excerpts. Emphasize mechanisms and trade-offs so "
                "learners can practice stronger reasoning. When a learning-gap "
                "root cause is provided, the content must repair that gap. "
                "Return ONLY JSON."
            )
            user = (
                f"Active pair: {session.get('subject')}\n"
                f"Paper focus: {paper_id or 'pair'}\n"
                f"Chapter {chapter_index}, topic {i + 1}/{CHAPTER_TOPIC_COUNT}: {topic}\n"
                f"{cause_block}"
                "Return JSON: "
                '{"title":"...","content":"2-4 short paragraphs for study",'
                '"test_prompt":"one open question that invites reasoning (why/how/trade-off), no hints",'
                '"rubric":"teacher-only grading notes emphasizing reasoning quality"}\n\n'
                f"Context excerpts:\n{contexts or '(no hits)'}"
            )
            cause_key = "|".join(
                f"{d.get('root_cause')}:{d.get('remediation_focus')}" for d in topic_causes[:3]
            )
            chapter_cache_key = (
                f"chapter|{paper_id}|{topic}|{chapter_index}|{cause_key}|{contexts[:500]}"
            )

            def _gen(user: str = user, system: str = system) -> str:
                return chat_impl(system=system, user=user)

            raw, _ = tutor_cache.cached_call("chapter", chapter_cache_key, _gen)
            try:
                parsed = _extract_json(str(raw))
            except (json.JSONDecodeError, TypeError):
                parsed = {
                    "title": topic,
                    "content": str(raw),
                    "test_prompt": (
                        f"Reason about {topic}: what it is, why it matters, "
                        "and one trade-off."
                    ),
                    "rubric": "Reward causal reasoning over buzzwords.",
                }
            title = str(parsed.get("title") or topic).strip()
            content = str(parsed.get("content") or "").strip()
            sections.append(
                {
                    "topic": topic,
                    "paper_id": paper_id,
                    "title": title,
                    "content": content,
                    "chunk_ids": [h.get("chunk_id") for h in hits],
                }
            )
            test_questions.append(
                {
                    "question_id": f"ch{chapter_index}-test-{i + 1}",
                    "topic": topic,
                    "paper_id": paper_id,
                    "prompt": str(
                        parsed.get("test_prompt")
                        or (
                            f"Reason about {topic}: mechanism + trade-off."
                        )
                    ).strip(),
                    "rubric": str(parsed.get("rubric") or "").strip(),
                }
            )

        demos = demo_lab.resolve_demos_for_topics(topics, limit=3)
        chapter["index"] = chapter_index
        chapter["title"] = f"{session.get('subject')} · Chapter {chapter_index}"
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
                "paper_id": s.get("paper_id"),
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
        "active_pair": _pair_public(session),
        "mind_map": mind_graph_svc.public_graph(session.get("mind_map")),
    }


def submit_test(
    *,
    session_id: str,
    answers: list[dict[str, Any]],
    explain: bool = False,
    decision_fn: DecisionFn | None = None,
    chat_fn: ChatFn | None = None,
    retrieve_fn: RetrieveFn | None = None,
    rotate_pair: bool = False,
) -> dict[str, Any]:
    """Grade chapter test via Decisions; queue misses for N+2; update mastery gates."""
    _ = explain
    _ = chat_fn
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
                f"Active pair: {session.get('subject')}\n"
                f"Chapter: {chapter_index}\n"
                f"Paper: {q.get('paper_id') or 'n/a'}\n"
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
                "paper_id": q.get("paper_id"),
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
                paper_id=q.get("paper_id"),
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

    # Learning-gap root cause BEFORE next-chapter plan / further prose.
    diagnoses = _diagnose_root_causes(
        session, ratings=ratings, decision_fn=decide, source="chapter_test"
    )
    _attach_root_causes_to_deferred(session, diagnoses)

    # Single Decisions graph update (no separate score+branch duplicate).
    graph = mind_graph_svc.decisions_update_graph(
        session.get("mind_map"),
        subject=session.get("subject") or "active pair",
        ratings=ratings,
        decision_fn=decide,
        source="chapter_test",
    )
    graph = mind_graph_svc.apply_root_cause_diagnoses(
        graph,
        diagnoses,
        mental_model=session.get("mental_model"),
    )
    session["mind_map"] = graph
    _sync_paper_mastery_from_graph(session)

    session["test"]["ratings"] = ratings
    session["test"]["root_causes"] = diagnoses
    session["test"]["submitted"] = True
    session["phase"] = "tested"

    gate_info = _check_pair_gate_and_maybe_rotate(
        session,
        decision_fn=decide,
        retrieve_fn=retrieve_fn or retrieve,
        auto_start_next=False,
    )
    if not gate_info.get("pair_cleared"):
        session = _plan_next_chapter(session, decision_fn=decide)
    else:
        session["next_chapter"] = None
        session["phase"] = "pair_complete"

    save_session(session)

    return {
        "session_id": session_id,
        "phase": session["phase"],
        "chapter_index": chapter_index,
        "results": [
            {
                "question_id": r["question_id"],
                "topic": r["topic"],
                "paper_id": r.get("paper_id"),
                "passed": r["passed"],
                "understanding": r["understanding"],
            }
            for r in ratings
        ],
        "root_causes": diagnoses,
        "passed_count": sum(1 for r in ratings if r["passed"]),
        "total": len(ratings),
        "explanation": None,
        "coaching_deferred_to_chapter": chapter_index + DEFERRED_OFFSET
        if deferred_queued
        else None,
        "deferred_queued": deferred_queued,
        "active_pair": _pair_public(session),
        "pair_gate": gate_info,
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
    remediation = _remediation_topics_from_diagnoses(
        list((session.get("test") or {}).get("root_causes") or [])
        or [
            d
            for d in (session.get("root_cause_diagnoses") or [])
            if d.get("source") == "chapter_test"
        ][-5:]
    )
    gaps = [
        str(n.get("label") or n.get("topic"))
        for n in nodes
        if n.get("status") == "gap"
        and (n.get("label") or n.get("topic"))
        and n.get("kind") != "paper"
    ]
    learning = [
        str(n.get("label") or n.get("topic"))
        for n in nodes
        if n.get("status") == "learning"
        and (n.get("label") or n.get("topic"))
        and n.get("kind") != "paper"
    ]
    # Prefer learning-gap remediation foci (why they keep failing) over generic fillers.
    candidates = list(remediation) + gaps + learning
    fillers = [
        f"{session.get('subject')} deeper practice",
        f"{session.get('subject')} edge cases",
        f"{session.get('subject')} systems view",
        f"{session.get('subject')} comparison across the pair",
        f"{session.get('subject')} hands-on checklist",
    ]
    for f in fillers:
        if f not in candidates:
            candidates.append(f)
    # Dedupe preserve order
    seen: set[str] = set()
    ordered: list[str] = []
    for t in candidates:
        if t and t not in seen:
            seen.add(t)
            ordered.append(t)
    candidates = ordered[:8] or [f"{session.get('subject')} review"]
    chapter_index = int(session.get("chapter_index") or 1)

    with traced_span(
        "tutor.next_chapter",
        trace_name="tutor-next-chapter",
        metadata={"session_id": session["session_id"], "chapter_index": chapter_index},
        tags=["tutor", "decisions"],
        input={"candidates": candidates, "remediation": remediation},
    ) as span:
        choices = [
            {
                "value": t,
                "description": f"Next chapter should fix learning gap around: {t}.",
            }
            for t in candidates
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
                                "Prefer remediation foci from learning-gap root causes "
                                "(missing prereq / shallow pattern / wrong mental model / "
                                "paper gap) — especially concepts they keep failing. "
                                "Not UX friction. "
                                f"Active mastery gate: {_gate_float(session)}."
                            ),
                        },
                        {
                            "type": "input_json",
                            "data": {
                                "subject": session.get("subject"),
                                "active_pair": _pair_public(session),
                                "chapter_index": chapter_index,
                                "mind_map": mind,
                                "test_ratings": (session.get("test") or {}).get("ratings"),
                                "root_causes": (session.get("test") or {}).get("root_causes"),
                                "remediation_foci": remediation,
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
                    "instructions": (
                        "Choose the primary concept to fix so they can finally learn it."
                    ),
                    "choices": choices,
                },
                {
                    "type": "predicate",
                    "name": "repeat_weak_topics",
                    "instructions": (
                        "Should the next chapter largely revisit concepts they keep "
                        "failing (same learning gap), not just new material?"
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
            next_topics.append(f"pair next-{len(next_topics) + 1}")

        session["next_chapter"] = {
            "from_chapter": chapter_index,
            "to_chapter": chapter_index + 1,
            "focus": focus,
            "topics": next_topics[:CHAPTER_TOPIC_COUNT],
            "repeat_weak_topics": repeat_weak,
            "root_causes": list((session.get("test") or {}).get("root_causes") or []),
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
    """Materialize the planned next chapter (N → N+1)."""
    session = load_session(session_id)
    plan = session.get("next_chapter")
    if not plan or not plan.get("topics"):
        raise ValueError("next chapter not planned — submit the chapter test first")
    if not session.get("test") or not session["test"].get("submitted"):
        raise ValueError("finish the current chapter test before advancing")

    _ = decision_fn
    new_index = int(plan.get("to_chapter") or (int(session.get("chapter_index") or 1) + 1))
    prev_topic_papers = dict((session.get("chapter") or {}).get("topic_papers") or {})
    topic_papers = {
        t: prev_topic_papers.get(t)
        or (session.get("active_pair") or [None])[i % max(1, len(session.get("active_pair") or [1]))]
        for i, t in enumerate(plan["topics"])
    }
    session["chapter_index"] = new_index
    session["chapter"] = {
        "index": new_index,
        "topics": list(plan["topics"])[:CHAPTER_TOPIC_COUNT],
        "topic_papers": topic_papers,
        # Carry learning-gap diagnoses that drove this plan into the next chapter.
        "root_causes": list(plan.get("root_causes") or (session.get("test") or {}).get("root_causes") or []),
        "title": None,
        "sections": None,
        "generated": False,
        "demos": [],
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
        "active_pair": _pair_public(session),
        "deferred_due_here": [
            _public_deferred(d)
            for d in (session.get("deferred_corrections") or [])
            if int(d.get("reveal_at_chapter") or -1) == new_index
        ],
    }


def advance_pair(
    *,
    session_id: str,
    retrieve_fn: RetrieveFn | None = None,
    decision_fn: DecisionFn | None = None,
    chat_fn: ChatFn | None = None,
    n_questions: int = DEFAULT_DIAGNOSTIC_N,
    seed: int | None = None,
) -> dict[str, Any]:
    """After both papers clear the gate: pick 2 new papers and start diagnostic."""
    _ = chat_fn  # pair rotation uses Decisions for mental model + diagnostic structure
    session = load_session(session_id)
    if session.get("phase") != "pair_complete":
        # Allow if both already clear even if phase lagged.
        gate = _gate_float(session)
        pair = list(session.get("active_pair") or [])
        if not pair or any(
            float(_paper_record(session, d).get("mastery") or 0) + 1e-9 < gate for d in pair
        ):
            raise ValueError(
                "active pair has not cleared the mastery gate — keep coaching"
            )

    retrieve_impl = retrieve_fn or retrieve
    decide = decision_fn or create_decision
    rng = random.Random(seed)
    session = _begin_next_pair(
        session,
        rng=rng,
        decision_fn=decide,
        retrieve_fn=retrieve_impl,
        n_questions=n_questions,
    )
    save_session(session)
    questions = session["diagnostic"]["questions"]
    first = questions[0]
    return {
        "session_id": session_id,
        "phase": session["phase"],
        "subject": session.get("subject"),
        "chapter_index": 0,
        "active_pair": _pair_public(session),
        "mental_model": {
            "papers": [
                {
                    "doc_id": p.get("doc_id"),
                    "title": p.get("title"),
                    "summary": p.get("summary"),
                    "concepts": [c.get("label") for c in (p.get("concepts") or [])],
                }
                for p in ((session.get("mental_model") or {}).get("papers") or [])
            ]
        },
        "mind_map": mind_graph_svc.public_graph(session.get("mind_map")),
        "question": _public_question(first, index=0, total=len(questions)),
        "done": False,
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
        "active_pair": _pair_public(session),
    }


def get_mind_map(session_id: str) -> dict[str, Any]:
    session = load_session(session_id)
    graph = mind_graph_svc.public_graph(session.get("mind_map"))
    return {
        "session_id": session_id,
        "phase": session.get("phase"),
        "chapter_index": session.get("chapter_index"),
        "mind_map": graph,
        "active_pair": _pair_public(session),
        "deferred_pending_count": sum(
            1
            for d in (session.get("deferred_corrections") or [])
            if not d.get("revealed")
        ),
    }


def get_papers(session_id: str | None = None) -> dict[str, Any]:
    """Inventory (+ optional session mastery overlay)."""
    if session_id:
        session = load_session(session_id)
        inventory = list(session.get("inventory") or [])
        overlay = []
        for p in inventory:
            rec = _paper_record(session, p["doc_id"])
            overlay.append(
                {
                    **p,
                    "mastery": float(rec.get("mastery") or 0),
                    "mastery_pct": round(float(rec.get("mastery") or 0) * 100, 1),
                    "status": rec.get("status"),
                    "cleared_gates": list(rec.get("cleared_gates") or []),
                }
            )
        return {
            "session_id": session_id,
            "gate": _gate_float(session),
            "active_pair": _pair_public(session),
            "papers": overlay,
            "count": len(overlay),
        }
    papers = list_inventory()
    return {"papers": papers, "count": len(papers)}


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
        "mastery_gate": _gate_float(session),
        "active_pair": _pair_public(session),
        "inventory_count": len(session.get("inventory") or []),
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
