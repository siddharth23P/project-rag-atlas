"""UX satisfaction metrics collector + JSON store for the parallel improve loop.

Persists under ``data/ux_metrics/`` (gitignored). Separate from tutor learning
memory — this track measures product UX proxies, not paper mastery.
"""

from __future__ import annotations

import json
import re
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag.config.paths import DATA_DIR

METRICS_DIR = DATA_DIR / "ux_metrics"
EVENTS_FILE = "events.jsonl"
BASELINE_FILE = "baseline.json"

# Canonical event names (satisfaction proxies).
EVENT_SESSION_START = "session_start"
EVENT_SESSION_COMPLETE = "session_complete"
EVENT_CHAPTER_ABANDON = "chapter_abandon"
EVENT_TEST_RETRY = "test_retry"
EVENT_FIRST_ANSWER = "first_answer"
EVENT_DEMO_ENGAGE = "demo_engage"
EVENT_RATING = "rating"
EVENT_SURFACE_VIEW = "surface_view"
EVENT_API_LATENCY = "api_latency"

KNOWN_EVENTS = frozenset(
    {
        EVENT_SESSION_START,
        EVENT_SESSION_COMPLETE,
        EVENT_CHAPTER_ABANDON,
        EVENT_TEST_RETRY,
        EVENT_FIRST_ANSWER,
        EVENT_DEMO_ENGAGE,
        EVENT_RATING,
        EVENT_SURFACE_VIEW,
        EVENT_API_LATENCY,
    }
)

# UI surfaces ↔ backend paths for attribution.
SURFACE_CATALOG = {
    "boot": {"ui": "view-boot", "api": ["/tutor/diagnostic/start"]},
    "diagnostic": {"ui": "view-quiz/diagnostic", "api": ["/tutor/diagnostic/answer"]},
    "chapter": {"ui": "view-chapter", "api": ["/tutor/chapter"]},
    "test": {"ui": "view-quiz/test", "api": ["/tutor/test"]},
    "results": {"ui": "view-results", "api": ["/tutor/advance"]},
    "mind_map": {"ui": "view-mind", "api": ["/tutor/mind-map"]},
    "demo_lab": {"ui": "demo-dock", "api": []},
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def metrics_dir() -> Path:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    return METRICS_DIR


def events_path() -> Path:
    return metrics_dir() / EVENTS_FILE


def decisions_dir() -> Path:
    d = metrics_dir() / "decisions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def snapshots_dir() -> Path:
    d = metrics_dir() / "snapshots"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _safe_session_id(session_id: str | None) -> str | None:
    if session_id is None:
        return None
    safe = re.sub(r"[^a-zA-Z0-9_-]", "", str(session_id))
    return safe or None


def record_event(
    *,
    event: str,
    surface: str | None = None,
    backend_path: str | None = None,
    session_id: str | None = None,
    value: float | int | None = None,
    props: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Append one UX metric event to the JSONL store."""
    name = (event or "").strip()
    if name not in KNOWN_EVENTS:
        raise ValueError(f"unknown ux event: {name!r}; expected one of {sorted(KNOWN_EVENTS)}")
    row: dict[str, Any] = {
        "event_id": str(uuid.uuid4()),
        "ts": _utc_now(),
        "event": name,
        "surface": surface,
        "backend_path": backend_path,
        "session_id": _safe_session_id(session_id),
        "value": value,
        "props": props or {},
    }
    path = events_path()
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def load_events(*, limit: int | None = None) -> list[dict[str, Any]]:
    path = events_path()
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if limit is not None and limit >= 0:
        return rows[-limit:]
    return rows


def _session_groups(events: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ev in events:
        sid = ev.get("session_id")
        if sid:
            groups[str(sid)].append(ev)
    return groups


def aggregate_metrics(events: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Compute satisfaction proxies from event log."""
    rows = events if events is not None else load_events()
    counts = Counter(str(r.get("event")) for r in rows)
    by_surface = Counter(
        str(r.get("surface") or "unknown") for r in rows if r.get("surface")
    )
    by_path = Counter(
        str(r.get("backend_path") or "unknown") for r in rows if r.get("backend_path")
    )

    groups = _session_groups(rows)
    n_sessions = len(groups)
    completed = 0
    abandoned_chapters = 0
    test_retries = 0
    demo_engages = 0
    first_answer_ms: list[float] = []
    ratings: list[float] = []

    for sid, sess_events in groups.items():
        kinds = {str(e.get("event")) for e in sess_events}
        if EVENT_SESSION_COMPLETE in kinds:
            completed += 1
        abandoned_chapters += sum(
            1 for e in sess_events if e.get("event") == EVENT_CHAPTER_ABANDON
        )
        test_retries += sum(1 for e in sess_events if e.get("event") == EVENT_TEST_RETRY)
        demo_engages += sum(1 for e in sess_events if e.get("event") == EVENT_DEMO_ENGAGE)
        for e in sess_events:
            if e.get("event") == EVENT_FIRST_ANSWER and e.get("value") is not None:
                try:
                    first_answer_ms.append(float(e["value"]))
                except (TypeError, ValueError):
                    pass
            if e.get("event") == EVENT_RATING and e.get("value") is not None:
                try:
                    ratings.append(float(e["value"]))
                except (TypeError, ValueError):
                    pass

    # Also count orphan/global events without session_id.
    for e in rows:
        if e.get("session_id"):
            continue
        if e.get("event") == EVENT_DEMO_ENGAGE:
            demo_engages += 1
        if e.get("event") == EVENT_RATING and e.get("value") is not None:
            try:
                ratings.append(float(e["value"]))
            except (TypeError, ValueError):
                pass

    completion_rate = (completed / n_sessions) if n_sessions else None
    abandon_rate = (abandoned_chapters / max(n_sessions, 1)) if n_sessions else None
    retry_rate = (test_retries / max(n_sessions, 1)) if n_sessions else None
    avg_ttfa_ms = (
        sum(first_answer_ms) / len(first_answer_ms) if first_answer_ms else None
    )
    avg_rating = sum(ratings) / len(ratings) if ratings else None

    return {
        "generated_at": _utc_now(),
        "event_count": len(rows),
        "session_count": n_sessions,
        "event_counts": dict(counts),
        "by_surface": dict(by_surface),
        "by_backend_path": dict(by_path),
        "proxies": {
            "session_completion_rate": completion_rate,
            "chapter_abandon_per_session": abandon_rate,
            "test_retry_per_session": retry_rate,
            "time_to_first_answer_ms_avg": avg_ttfa_ms,
            "demo_engagement_count": demo_engages,
            "explicit_rating_avg": avg_rating,
            "explicit_rating_n": len(ratings),
            "sessions_completed": completed,
        },
        "surfaces": SURFACE_CATALOG,
    }


def default_baseline() -> dict[str, Any]:
    """Healthy-floor defaults used when no baseline file exists."""
    return {
        "session_completion_rate_min": 0.55,
        "chapter_abandon_per_session_max": 0.35,
        "test_retry_per_session_max": 0.5,
        "time_to_first_answer_ms_max": 12000.0,
        "explicit_rating_min": 3.5,
    }


def load_baseline() -> dict[str, Any]:
    path = metrics_dir() / BASELINE_FILE
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {**default_baseline(), **data}
        except json.JSONDecodeError:
            pass
    return default_baseline()


def save_baseline(baseline: dict[str, Any]) -> Path:
    path = metrics_dir() / BASELINE_FILE
    path.write_text(json.dumps(baseline, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def save_snapshot(agg: dict[str, Any] | None = None) -> Path:
    payload = agg if agg is not None else aggregate_metrics()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = snapshots_dir() / f"snapshot_{stamp}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def seed_demo_events() -> list[dict[str, Any]]:
    """Deterministic sample events for dry-run / tests (does not require LLM)."""
    sid_a = "demo_sess_alpha"
    sid_b = "demo_sess_beta"
    out: list[dict[str, Any]] = []
    out.append(
        record_event(
            event=EVENT_SESSION_START,
            surface="boot",
            backend_path="/tutor/diagnostic/start",
            session_id=sid_a,
        )
    )
    out.append(
        record_event(
            event=EVENT_FIRST_ANSWER,
            surface="diagnostic",
            backend_path="/tutor/diagnostic/answer",
            session_id=sid_a,
            value=1800,
        )
    )
    out.append(
        record_event(
            event=EVENT_SESSION_COMPLETE,
            surface="results",
            backend_path="/tutor/advance",
            session_id=sid_a,
        )
    )
    out.append(
        record_event(
            event=EVENT_SESSION_START,
            surface="boot",
            backend_path="/tutor/diagnostic/start",
            session_id=sid_b,
        )
    )
    out.append(
        record_event(
            event=EVENT_CHAPTER_ABANDON,
            surface="chapter",
            backend_path="/tutor/chapter",
            session_id=sid_b,
            props={"chapter_index": 1},
        )
    )
    out.append(
        record_event(
            event=EVENT_TEST_RETRY,
            surface="test",
            backend_path="/tutor/test",
            session_id=sid_b,
            value=2,
        )
    )
    out.append(
        record_event(
            event=EVENT_DEMO_ENGAGE,
            surface="demo_lab",
            session_id=sid_b,
            props={"engine": "softmax"},
        )
    )
    out.append(record_event(event=EVENT_RATING, surface="results", session_id=sid_b, value=2.0))
    return out
