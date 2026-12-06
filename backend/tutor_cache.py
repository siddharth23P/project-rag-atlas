"""Tutor cost controls: stable prompt prefixes + semantic response cache.

- Prefix: reuse ``rag.openai_cache`` padding so Chat/Decisions share a ≥1024-token
  stable head when ``OPENAI_PROMPT_CACHE=1`` (default).
- Semantic cache: embed keys with ``text-embedding-3-small``; skip redundant
  retrieve / chapter / score generations when cosine similarity ≥ threshold.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from pathlib import Path
from typing import Any, Callable

from rag.config.paths import DATA_DIR
from rag.openai_cache import (
    MIN_PROMPT_CACHE_PREFIX_TOKENS,
    cacheable_chat_messages,
    count_prefix_tokens,
    prompt_cache_enabled,
    protocol_for_system,
)

CACHE_DIR = DATA_DIR / "tutor_cache"
DEFAULT_SIM_THRESHOLD = 0.92
EmbedFn = Callable[[str], list[float]]

# Shared tutor protocol — identical bytes on every Chat/Decisions call.
TUTOR_SYSTEM_CORE = (
    "You are ATLAS, an adaptive RAG learning tutor over research_chunks_v1. "
    "Ground claims in retrieved excerpts when provided. Prefer mechanistic, "
    "hit-and-trial reasoning over shallow buzzwords. Never leak answer keys or "
    "hints into learner-facing prompts."
)

_TUTOR_PROTOCOL_CORE = """\
## ATLAS tutor protocol (stable prefix — do not vary per turn)

1. Corpus is research_chunks_v1; prefer retrieved excerpts over prior knowledge.
2. Decisions (gpt-6-luna) handles nearly all tutor logic: mental-model structure,
   diagnostic Q structure, scores, gates, graph, chapter topics, paper-pair readiness.
3. Chat (gpt-4.1-mini) is used ONLY for long free-form chapter / N+2 coaching prose.
4. Scoring rewards hit-and-trial / causal reasoning; downranks low-effort noob answers.
5. Never reveal rubrics, expected answers, or coaching during diagnostic or chapter tests.
6. Deferred coaching reveals only at chapter N+2 for misses from chapter N.
7. Knowledge graph nodes carry paper_id, understanding, mastery, status; edges are
   prereq | related | mastery.
8. Active loop: inventory → pick 2 papers below gate → mental model → diagnose →
   chapter+Q&A → update per-paper mastery → next pair when both ≥ gate.
9. Gates deepen 80% → 90% → 95% → 100%; both papers in a pair must clear the
   current gate before drawing a new pair.
10. Keep formal retrieve defaults unchanged (dense unless caller overrides).
11. Prefer cache hits and this identical prefix over new generations.
12. Output formats requested by the caller (JSON vs plain text) take precedence
    after this protocol block.

This protocol is identical on every request so OpenAI prompt-prefix caching can
reuse the KV prefix across tutor Chat and Decisions calls.
"""

_CACHE_PAD_LINE = (
    "Stable ATLAS tutor prompt-cache pad (identical every call; not task content): "
    "reuse this KV prefix across diagnostic, chapter, score, and graph turns. "
)

# RLock: _append_ns holds the lock and may call _load_ns.
_lock = threading.RLock()
_mem: dict[str, list[dict[str, Any]]] = {}


def tutor_protocol_for_system(system: str | None = None) -> str:
    """Pad tutor protocol so ``system + protocol`` ≥ cache floor."""
    system = system or TUTOR_SYSTEM_CORE
    if not prompt_cache_enabled():
        return ""
    # Prefer shared padding helper when system matches; else pad our protocol.
    try:
        return protocol_for_system(system)
    except Exception:  # noqa: BLE001 — fall through to local pad
        pass
    protocol = _TUTOR_PROTOCOL_CORE.rstrip() + "\n\n## Stable cache-prefix padding\n\n"
    n = 0
    while count_prefix_tokens(system, protocol) < MIN_PROMPT_CACHE_PREFIX_TOKENS:
        n += 1
        protocol += f"{n}. {_CACHE_PAD_LINE}\n"
        if n > 2000:
            raise RuntimeError("failed to pad tutor protocol to prompt-cache floor")
    return protocol


def decisions_prefix_text() -> str:
    """Stable text prepended to Decisions ``input`` for prefix caching."""
    if not prompt_cache_enabled():
        return (
            "ATLAS tutor Decisions (gpt-6-luna): score reasoning quality; "
            "update mastery/gates/graph as instructed.\n\n"
        )
    system = TUTOR_SYSTEM_CORE
    protocol = tutor_protocol_for_system(system)
    return f"{system}\n\n{protocol}\n\n## Variable evidence follows\n\n"


def chat_messages(*, system: str, user: str) -> list[dict[str, Any]]:
    """Chat messages with stable prefix first when caching is on."""
    return cacheable_chat_messages(
        system=system,
        user=user,
        protocol=tutor_protocol_for_system(system),
    )


def cache_dir() -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0 or nb <= 0:
        return 0.0
    return float(dot / (math.sqrt(na) * math.sqrt(nb)))


def _namespace_path(namespace: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in namespace)[:64]
    return cache_dir() / f"{safe}.jsonl"


def _load_ns(namespace: str) -> list[dict[str, Any]]:
    with _lock:
        if namespace in _mem:
            return _mem[namespace]
        path = _namespace_path(namespace)
        rows: list[dict[str, Any]] = []
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        _mem[namespace] = rows
        return rows


def _append_ns(namespace: str, row: dict[str, Any]) -> None:
    with _lock:
        rows = _load_ns(namespace)
        rows.append(row)
        # Cap memory growth; keep newest 256.
        if len(rows) > 256:
            rows[:] = rows[-256:]
        _mem[namespace] = rows
        path = _namespace_path(namespace)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _default_embed(text: str) -> list[float]:
    """Embed cache keys; never block forever on network in unit tests."""
    import os

    if os.environ.get("TUTOR_CACHE_HASH_ONLY", "").strip() in {"1", "true", "TRUE"}:
        # Deterministic pseudo-embedding from hash (tests / offline).
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [b / 255.0 for b in digest[:32]]
    from rag.ingest.embed import embed_query

    return embed_query(text)


def lookup(
    namespace: str,
    key_text: str,
    *,
    threshold: float = DEFAULT_SIM_THRESHOLD,
    embed_fn: EmbedFn | None = None,
    exact_only: bool = False,
) -> Any | None:
    """Return cached value if a near-duplicate key exists, else None.

    ``exact_only=True`` disables cosine matching (required for Decisions scores —
    near-duplicate evidence must not reuse another answer's verdict).
    """
    if not (key_text or "").strip():
        return None
    rows = _load_ns(namespace)
    if not rows:
        return None
    # Exact hash short-circuit before embedding.
    digest = hashlib.sha256(key_text.encode("utf-8")).hexdigest()
    for row in reversed(rows):
        if row.get("sha256") == digest:
            return row.get("value")
    if exact_only:
        return None
    embed = embed_fn or _default_embed
    try:
        vec = embed(key_text)
    except Exception:  # noqa: BLE001 — cache miss on embed failure
        return None
    best = None
    best_sim = -1.0
    for row in reversed(rows):
        cached_vec = row.get("embedding")
        if not isinstance(cached_vec, list):
            continue
        sim = _cosine(vec, cached_vec)
        if sim > best_sim:
            best_sim = sim
            best = row
    if best is not None and best_sim >= threshold:
        return best.get("value")
    return None


def store(
    namespace: str,
    key_text: str,
    value: Any,
    *,
    embed_fn: EmbedFn | None = None,
    exact_only: bool = False,
) -> None:
    digest = hashlib.sha256(key_text.encode("utf-8")).hexdigest()
    vec: list[float] = []
    if not exact_only:
        embed = embed_fn or _default_embed
        try:
            vec = embed(key_text)
        except Exception:  # noqa: BLE001
            vec = []
    row = {
        "sha256": digest,
        "key_preview": key_text[:240],
        "embedding": vec,
        "value": value,
        "stored_at": time.time(),
        "exact_only": bool(exact_only),
    }
    _append_ns(namespace, row)
    try:
        from backend import tutor_memory

        tutor_memory.upsert_cache_row(
            namespace=namespace,
            sha256=digest,
            key_preview=row["key_preview"],
            embedding=vec,
            value=value,
            stored_at=row["stored_at"],
        )
    except Exception:  # noqa: BLE001 — JSONL cache remains usable if DB fails
        pass


def cached_call(
    namespace: str,
    key_text: str,
    producer: Callable[[], Any],
    *,
    threshold: float = DEFAULT_SIM_THRESHOLD,
    embed_fn: EmbedFn | None = None,
    enabled: bool = True,
    exact_only: bool = False,
) -> tuple[Any, bool]:
    """Return ``(value, cache_hit)``. Producer runs only on miss."""
    if enabled:
        hit = lookup(
            namespace,
            key_text,
            threshold=threshold,
            embed_fn=embed_fn,
            exact_only=exact_only,
        )
        if hit is not None:
            return hit, True
    value = producer()
    if enabled:
        store(namespace, key_text, value, embed_fn=embed_fn, exact_only=exact_only)
    return value, False
