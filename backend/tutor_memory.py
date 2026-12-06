"""Durable tutor memory DB (SQLite) with typed memory kinds.

Memory types:
- ``episodic`` / session — full session JSON (phase, deferred queue, gates, pair)
- ``knowledge_graph`` — nodes + edges (+ paper_mastery map) per session
- ``paper_mastery`` — per-paper mastery %, cleared gates, status
- ``semantic_cache`` — retrieve/chapter/score cache rows (keys + embeddings + values)

File: ``data/tutor_memory/atlas_memory.sqlite`` (schema versioned).
Export/import of the whole bundle lives in ``backend/tutor_bundle.py``.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from rag.config.paths import DATA_DIR

SCHEMA_VERSION = 1
MEMORY_DIR = DATA_DIR / "tutor_memory"
DB_PATH = MEMORY_DIR / "atlas_memory.sqlite"

MEMORY_KINDS = (
    "episodic",
    "knowledge_graph",
    "paper_mastery",
    "semantic_cache",
)

_lock = threading.Lock()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def memory_dir() -> Path:
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    return MEMORY_DIR


def db_path() -> Path:
    memory_dir()
    return DB_PATH


def connect(path: Path | None = None) -> sqlite3.Connection:
    p = path or db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def ensure_schema(conn: sqlite3.Connection | None = None) -> None:
    own = conn is None
    conn = conn or connect()
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
              key TEXT PRIMARY KEY,
              value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
              session_id TEXT PRIMARY KEY,
              subject TEXT,
              phase TEXT,
              mastery_gate REAL,
              payload_json TEXT NOT NULL,
              created_at TEXT,
              updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS graph_nodes (
              session_id TEXT NOT NULL,
              node_id TEXT NOT NULL,
              label TEXT,
              kind TEXT,
              paper_id TEXT,
              understanding REAL,
              mastery REAL,
              status TEXT,
              source TEXT,
              payload_json TEXT,
              PRIMARY KEY (session_id, node_id),
              FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS graph_edges (
              session_id TEXT NOT NULL,
              edge_id TEXT NOT NULL,
              source TEXT NOT NULL,
              target TEXT NOT NULL,
              rel TEXT NOT NULL,
              weight REAL,
              payload_json TEXT,
              PRIMARY KEY (session_id, edge_id),
              FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS paper_mastery (
              session_id TEXT NOT NULL,
              doc_id TEXT NOT NULL,
              title TEXT,
              mastery REAL NOT NULL DEFAULT 0,
              status TEXT,
              cleared_gates_json TEXT,
              topics_json TEXT,
              updated_at TEXT NOT NULL,
              PRIMARY KEY (session_id, doc_id),
              FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS semantic_cache (
              namespace TEXT NOT NULL,
              sha256 TEXT NOT NULL,
              key_preview TEXT,
              embedding_json TEXT,
              value_json TEXT NOT NULL,
              stored_at REAL,
              PRIMARY KEY (namespace, sha256)
            );

            CREATE INDEX IF NOT EXISTS idx_graph_nodes_paper
              ON graph_nodes(session_id, paper_id);
            CREATE INDEX IF NOT EXISTS idx_paper_mastery_doc
              ON paper_mastery(doc_id);
            CREATE INDEX IF NOT EXISTS idx_cache_ns
              ON semantic_cache(namespace);
            """
        )
        cur = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'")
        row = cur.fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO meta(key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('created_at', ?)",
                (_utc_now(),),
            )
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('updated_at', ?)",
            (_utc_now(),),
        )
        conn.commit()
    finally:
        if own:
            conn.close()


def upsert_session(session: dict[str, Any], *, conn: sqlite3.Connection | None = None) -> None:
    """Persist episodic session + graph + paper mastery rows."""
    ensure_schema(conn)
    own = conn is None
    conn = conn or connect()
    try:
        with _lock:
            sid = str(session["session_id"])
            conn.execute(
                """
                INSERT INTO sessions(session_id, subject, phase, mastery_gate, payload_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                  subject=excluded.subject,
                  phase=excluded.phase,
                  mastery_gate=excluded.mastery_gate,
                  payload_json=excluded.payload_json,
                  updated_at=excluded.updated_at
                """,
                (
                    sid,
                    session.get("subject"),
                    session.get("phase"),
                    float(session.get("mastery_gate") or 0.8),
                    json.dumps(session, ensure_ascii=False),
                    session.get("created_at") or _utc_now(),
                    session.get("updated_at") or _utc_now(),
                ),
            )
            _sync_graph(conn, sid, session.get("mind_map") or {})
            _sync_paper_mastery(conn, sid, session.get("papers") or {})
            conn.commit()
    finally:
        if own:
            conn.close()


def _sync_graph(conn: sqlite3.Connection, session_id: str, graph: dict[str, Any]) -> None:
    conn.execute("DELETE FROM graph_nodes WHERE session_id = ?", (session_id,))
    conn.execute("DELETE FROM graph_edges WHERE session_id = ?", (session_id,))
    for n in graph.get("nodes") or []:
        if not isinstance(n, dict) or not n.get("id"):
            continue
        conn.execute(
            """
            INSERT INTO graph_nodes(
              session_id, node_id, label, kind, paper_id, understanding, mastery,
              status, source, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                str(n["id"]),
                n.get("label"),
                n.get("kind"),
                n.get("paper_id"),
                float(n.get("understanding") or 0),
                float(n.get("mastery") or 0),
                n.get("status"),
                n.get("source"),
                json.dumps(n, ensure_ascii=False),
            ),
        )
    for e in graph.get("edges") or []:
        if not isinstance(e, dict) or not e.get("id"):
            continue
        conn.execute(
            """
            INSERT INTO graph_edges(
              session_id, edge_id, source, target, rel, weight, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                str(e["id"]),
                e.get("source"),
                e.get("target"),
                e.get("rel"),
                float(e.get("weight") or 0.5),
                json.dumps(e, ensure_ascii=False),
            ),
        )


def _sync_paper_mastery(
    conn: sqlite3.Connection, session_id: str, papers: dict[str, Any]
) -> None:
    conn.execute("DELETE FROM paper_mastery WHERE session_id = ?", (session_id,))
    now = _utc_now()
    for doc_id, rec in (papers or {}).items():
        if not isinstance(rec, dict):
            continue
        conn.execute(
            """
            INSERT INTO paper_mastery(
              session_id, doc_id, title, mastery, status, cleared_gates_json,
              topics_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                str(doc_id),
                rec.get("title"),
                float(rec.get("mastery") or 0),
                rec.get("status"),
                json.dumps(list(rec.get("cleared_gates") or []), ensure_ascii=False),
                json.dumps(list(rec.get("topics") or []), ensure_ascii=False),
                now,
            ),
        )


def upsert_cache_row(
    *,
    namespace: str,
    sha256: str,
    key_preview: str | None,
    embedding: list[float] | None,
    value: Any,
    stored_at: float | None = None,
    conn: sqlite3.Connection | None = None,
) -> None:
    ensure_schema(conn)
    own = conn is None
    conn = conn or connect()
    try:
        with _lock:
            conn.execute(
                """
                INSERT INTO semantic_cache(
                  namespace, sha256, key_preview, embedding_json, value_json, stored_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(namespace, sha256) DO UPDATE SET
                  key_preview=excluded.key_preview,
                  embedding_json=excluded.embedding_json,
                  value_json=excluded.value_json,
                  stored_at=excluded.stored_at
                """,
                (
                    namespace,
                    sha256,
                    key_preview,
                    json.dumps(embedding or [], ensure_ascii=False),
                    json.dumps(value, ensure_ascii=False),
                    stored_at,
                ),
            )
            conn.commit()
    finally:
        if own:
            conn.close()


def load_session(session_id: str, *, conn: sqlite3.Connection | None = None) -> dict[str, Any] | None:
    ensure_schema(conn)
    own = conn is None
    conn = conn or connect()
    try:
        cur = conn.execute(
            "SELECT payload_json FROM sessions WHERE session_id = ?", (session_id,)
        )
        row = cur.fetchone()
        if not row:
            return None
        return json.loads(row["payload_json"])
    finally:
        if own:
            conn.close()


def list_sessions(*, conn: sqlite3.Connection | None = None) -> list[dict[str, Any]]:
    ensure_schema(conn)
    own = conn is None
    conn = conn or connect()
    try:
        cur = conn.execute(
            "SELECT session_id, subject, phase, mastery_gate, created_at, updated_at "
            "FROM sessions ORDER BY updated_at DESC"
        )
        return [dict(r) for r in cur.fetchall()]
    finally:
        if own:
            conn.close()


def export_tables_as_dicts(*, conn: sqlite3.Connection | None = None) -> dict[str, Any]:
    """Dump all memory kinds for JSON sidecar / debugging."""
    ensure_schema(conn)
    own = conn is None
    conn = conn or connect()
    try:
        out: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "kinds": {}}
        for table, kind in (
            ("sessions", "episodic"),
            ("graph_nodes", "knowledge_graph_nodes"),
            ("graph_edges", "knowledge_graph_edges"),
            ("paper_mastery", "paper_mastery"),
            ("semantic_cache", "semantic_cache"),
        ):
            cur = conn.execute(f"SELECT * FROM {table}")
            out["kinds"][kind] = [dict(r) for r in cur.fetchall()]
        cur = conn.execute("SELECT key, value FROM meta")
        out["meta"] = {r["key"]: r["value"] for r in cur.fetchall()}
        return out
    finally:
        if own:
            conn.close()


def import_cache_rows(rows: Iterable[dict[str, Any]], *, conn: sqlite3.Connection | None = None) -> int:
    n = 0
    for row in rows:
        upsert_cache_row(
            namespace=str(row.get("namespace") or "default"),
            sha256=str(row.get("sha256") or ""),
            key_preview=row.get("key_preview"),
            embedding=row.get("embedding") if isinstance(row.get("embedding"), list) else [],
            value=row.get("value"),
            stored_at=row.get("stored_at"),
            conn=conn,
        )
        n += 1
    return n


def stats(*, conn: sqlite3.Connection | None = None) -> dict[str, Any]:
    ensure_schema(conn)
    own = conn is None
    conn = conn or connect()
    try:
        def _count(table: str) -> int:
            return int(conn.execute(f"SELECT COUNT(*) AS c FROM {table}").fetchone()["c"])

        return {
            "schema_version": SCHEMA_VERSION,
            "db_path": str(db_path()),
            "sessions": _count("sessions"),
            "graph_nodes": _count("graph_nodes"),
            "graph_edges": _count("graph_edges"),
            "paper_mastery": _count("paper_mastery"),
            "semantic_cache": _count("semantic_cache"),
        }
    finally:
        if own:
            conn.close()
