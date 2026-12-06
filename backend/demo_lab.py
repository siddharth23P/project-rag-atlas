"""Interactive demo registry for the adaptive tutor.

Agents (via MCP) and chapter generation share this JSON-backed lab:
register demos, attach them to topics, and resolve demos for a chapter.
Built-in engines are rendered live in ``frontend/demos.js``.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag.config.paths import DATA_DIR

LAB_DIR = DATA_DIR / "tutor_lab"
DEMOS_PATH = LAB_DIR / "demos.json"
LESSONS_PATH = LAB_DIR / "lessons.json"

# Engines implemented in the browser lab (params → live metrics/viz).
BUILTIN_ENGINES: dict[str, dict[str, Any]] = {
    "softmax_temperature": {
        "viz_type": "bars",
        "title": "Softmax temperature",
        "description": "Sharpen or flatten attention weights with temperature.",
        "params": [
            {"name": "temperature", "label": "T", "min": 0.15, "max": 4.0, "step": 0.05, "default": 1.0},
            {"name": "logit_spread", "label": "logit spread", "min": 0.5, "max": 6.0, "step": 0.1, "default": 2.5},
        ],
        "metrics": ["entropy", "max_prob", "effective_n"],
        "topic_hints": ["attention", "scaled-dot-product", "softmax", "transformers"],
    },
    "scaled_dot_product": {
        "viz_type": "heatmap",
        "title": "Scaled dot-product attention",
        "description": "See how 1/√d_k stabilizes the score distribution.",
        "params": [
            {"name": "d_k", "label": "d_k", "min": 8, "max": 256, "step": 8, "default": 64},
            {"name": "raw_dot", "label": "raw Q·K", "min": 1.0, "max": 40.0, "step": 0.5, "default": 12.0},
        ],
        "metrics": ["unscaled_max", "scaled_max", "peak_ratio"],
        "topic_hints": ["attention", "scaled-dot-product", "transformers"],
    },
    "rrf_fusion": {
        "viz_type": "ranks",
        "title": "RRF hybrid fusion",
        "description": "Fuse dense + lexical ranks; tweak k and watch winners flip.",
        "params": [
            {"name": "rrf_k", "label": "RRF k", "min": 1, "max": 120, "step": 1, "default": 60},
            {"name": "dense_weight", "label": "dense weight", "min": 0.0, "max": 2.0, "step": 0.05, "default": 1.0},
            {"name": "lex_weight", "label": "lex weight", "min": 0.0, "max": 2.0, "step": 0.05, "default": 1.0},
        ],
        "metrics": ["top_doc", "margin", "overlap"],
        "topic_hints": ["rag", "retrieval", "hybrid", "rrf", "qdrant"],
    },
    "chunk_overlap": {
        "viz_type": "timeline",
        "title": "Chunk size vs overlap",
        "description": "How chunking changes boundary coverage and duplication.",
        "params": [
            {"name": "chunk_size", "label": "chunk size", "min": 200, "max": 2000, "step": 50, "default": 1000},
            {"name": "overlap", "label": "overlap", "min": 0, "max": 400, "step": 10, "default": 150},
        ],
        "metrics": ["n_chunks", "dup_ratio", "boundary_risk"],
        "topic_hints": ["rag", "chunking", "ingest", "indexing"],
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_lab_dirs() -> None:
    LAB_DIR.mkdir(parents=True, exist_ok=True)
    if not DEMOS_PATH.is_file():
        DEMOS_PATH.write_text(
            json.dumps({"demos": {}, "topic_index": {}, "updated_at": _utc_now()}, indent=2)
            + "\n",
            encoding="utf-8",
        )
    if not LESSONS_PATH.is_file():
        LESSONS_PATH.write_text(
            json.dumps({"lessons": {}, "updated_at": _utc_now()}, indent=2) + "\n",
            encoding="utf-8",
        )


def _load_demos() -> dict[str, Any]:
    ensure_lab_dirs()
    return json.loads(DEMOS_PATH.read_text(encoding="utf-8"))


def _save_demos(data: dict[str, Any]) -> None:
    ensure_lab_dirs()
    data["updated_at"] = _utc_now()
    DEMOS_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _load_lessons() -> dict[str, Any]:
    ensure_lab_dirs()
    return json.loads(LESSONS_PATH.read_text(encoding="utf-8"))


def _save_lessons(data: dict[str, Any]) -> None:
    ensure_lab_dirs()
    data["updated_at"] = _utc_now()
    LESSONS_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def list_engines() -> list[dict[str, Any]]:
    return [
        {"engine": key, **{k: v for k, v in meta.items() if k != "topic_hints"}, "topic_hints": meta.get("topic_hints", [])}
        for key, meta in BUILTIN_ENGINES.items()
    ]


def register_demo(
    *,
    engine: str,
    demo_id: str | None = None,
    title: str | None = None,
    topics: list[str] | None = None,
    params_override: list[dict[str, Any]] | None = None,
    metrics_override: list[str] | None = None,
    viz_type: str | None = None,
    description: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Scaffold/register a demo bound to a built-in engine (or custom viz_type)."""
    if engine not in BUILTIN_ENGINES and not viz_type:
        raise ValueError(
            f"unknown engine {engine!r}; use list_engines() or pass viz_type for custom"
        )
    base = dict(BUILTIN_ENGINES.get(engine) or {})
    demo_id = (demo_id or f"{engine}-{uuid.uuid4().hex[:8]}").strip()
    demo_id = re.sub(r"[^a-zA-Z0-9_-]", "-", demo_id)
    topics_norm = [t.strip().lower() for t in (topics or base.get("topic_hints") or []) if t.strip()]

    demo = {
        "id": demo_id,
        "engine": engine,
        "title": title or base.get("title") or demo_id,
        "description": description or base.get("description") or "",
        "viz_type": viz_type or base.get("viz_type") or "bars",
        "params": params_override or list(base.get("params") or []),
        "metrics": metrics_override or list(base.get("metrics") or []),
        "topics": topics_norm,
        "metadata": metadata or {},
        "created_at": _utc_now(),
    }

    data = _load_demos()
    demos = data.setdefault("demos", {})
    if demo_id in demos and demos[demo_id].get("created_at"):
        demo["created_at"] = demos[demo_id]["created_at"]
        demo["updated_at"] = _utc_now()
    demos[demo_id] = demo

    topic_index = data.setdefault("topic_index", {})
    for t in topics_norm:
        bucket = list(topic_index.get(t) or [])
        if demo_id not in bucket:
            bucket.append(demo_id)
        topic_index[t] = bucket

    _save_demos(data)
    return demo


def attach_demo_to_topic(demo_id: str, topic: str) -> dict[str, Any]:
    topic = topic.strip().lower()
    if not topic:
        raise ValueError("topic required")
    data = _load_demos()
    demos = data.get("demos") or {}
    if demo_id not in demos:
        raise KeyError(f"demo not found: {demo_id}")
    demo = demos[demo_id]
    topics = list(demo.get("topics") or [])
    if topic not in topics:
        topics.append(topic)
    demo["topics"] = topics
    demo["updated_at"] = _utc_now()
    demos[demo_id] = demo
    topic_index = data.setdefault("topic_index", {})
    bucket = list(topic_index.get(topic) or [])
    if demo_id not in bucket:
        bucket.append(demo_id)
    topic_index[topic] = bucket
    data["demos"] = demos
    _save_demos(data)
    return demo


def list_demos(topic: str | None = None) -> list[dict[str, Any]]:
    data = _load_demos()
    demos = list((data.get("demos") or {}).values())
    if topic:
        t = topic.strip().lower()
        demos = [d for d in demos if t in (d.get("topics") or [])]
    return demos


def ensure_default_demos() -> list[dict[str, Any]]:
    """Idempotently seed one demo per built-in engine."""
    existing = {d["id"]: d for d in list_demos()}
    out = []
    for engine, meta in BUILTIN_ENGINES.items():
        demo_id = f"builtin-{engine.replace('_', '-')}"
        if demo_id in existing:
            out.append(existing[demo_id])
            continue
        out.append(
            register_demo(
                engine=engine,
                demo_id=demo_id,
                title=meta["title"],
                topics=list(meta.get("topic_hints") or []),
            )
        )
    return out


def resolve_demos_for_topics(topics: list[str], *, limit: int = 3) -> list[dict[str, Any]]:
    """Pick demos for chapter topics (keyword overlap + topic index)."""
    ensure_default_demos()
    data = _load_demos()
    demos = data.get("demos") or {}
    topic_index = data.get("topic_index") or {}
    scored: dict[str, float] = {}
    norms = [t.strip().lower() for t in topics if t and t.strip()]

    for t in norms:
        for demo_id in topic_index.get(t) or []:
            scored[demo_id] = scored.get(demo_id, 0) + 3.0
        for token in re.split(r"[^a-z0-9]+", t):
            if len(token) < 3:
                continue
            for demo_id, demo in demos.items():
                blob = " ".join(
                    [
                        str(demo.get("title") or ""),
                        str(demo.get("engine") or ""),
                        " ".join(demo.get("topics") or []),
                    ]
                ).lower()
                if token in blob:
                    scored[demo_id] = scored.get(demo_id, 0) + 1.0

    if not scored:
        # Fallback: engines whose topic_hints overlap any chapter topic token.
        for engine, meta in BUILTIN_ENGINES.items():
            hints = " ".join(meta.get("topic_hints") or []).lower()
            if any(any(tok in hints for tok in re.split(r"[^a-z0-9]+", t) if len(tok) > 2) for t in norms):
                demo_id = f"builtin-{engine.replace('_', '-')}"
                scored[demo_id] = 1.0

    ordered = sorted(scored.keys(), key=lambda i: (-scored[i], i))[: max(1, limit)]
    return [demos[i] for i in ordered if i in demos]


def upsert_lesson_section(
    *,
    lesson_key: str,
    topic: str,
    title: str,
    content: str,
    session_id: str | None = None,
    chapter_index: int | None = None,
    demo_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Create/update lesson content an agent authored for a topic."""
    data = _load_lessons()
    lessons = data.setdefault("lessons", {})
    key = lesson_key.strip() or f"{topic}-{uuid.uuid4().hex[:8]}"
    section = {
        "lesson_key": key,
        "topic": topic,
        "title": title,
        "content": content,
        "session_id": session_id,
        "chapter_index": chapter_index,
        "demo_ids": list(demo_ids or []),
        "updated_at": _utc_now(),
    }
    prev = lessons.get(key) or {}
    if prev.get("created_at"):
        section["created_at"] = prev["created_at"]
    else:
        section["created_at"] = _utc_now()
    lessons[key] = section
    _save_lessons(data)
    return section


def get_lesson(lesson_key: str) -> dict[str, Any] | None:
    data = _load_lessons()
    return (data.get("lessons") or {}).get(lesson_key)


def list_lessons(topic: str | None = None) -> list[dict[str, Any]]:
    lessons = list((_load_lessons().get("lessons") or {}).values())
    if topic:
        t = topic.strip().lower()
        lessons = [x for x in lessons if str(x.get("topic") or "").lower() == t]
    return lessons
