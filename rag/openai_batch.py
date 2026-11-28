"""OpenAI Batch API helpers for latency-tolerant bulk embed/chat work.

Prefer this path for formal @k gold answers, multi-doc ``--from-lock`` indexing,
and other Wave E jobs where a ≤24h turnaround is acceptable. Interactive smoke
and single-query retrieve stay on the sync API.

Enable via ``OPENAI_USE_BATCH=1`` (or ``use_batch=True`` kwargs). Falls back to
sync automatically when item count is below ``OPENAI_BATCH_MIN_ITEMS``.
"""

from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass
from typing import Any, Literal

from rag.config import get_settings
from rag.ingest.embed import require_openai_api_key

BatchEndpoint = Literal["/v1/embeddings", "/v1/chat/completions"]

# OpenAI per-request embed input cap we already use in sync path.
_EMBED_INPUT_CHUNK = 64


@dataclass(frozen=True)
class BatchJobResult:
    """Outcome of one Batch API job (ordered by custom_id sort key when numeric)."""

    batch_id: str
    endpoint: str
    n_requests: int
    n_succeeded: int
    n_failed: int
    results_by_custom_id: dict[str, Any]
    errors_by_custom_id: dict[str, str]
    used_batch: bool = True


def batch_enabled(*, override: bool | None = None) -> bool:
    """Return whether Batch API should be used (env / Settings)."""
    if override is not None:
        return override
    return bool(get_settings().openai_use_batch)


def batch_min_items() -> int:
    return int(get_settings().openai_batch_min_items)


def should_use_batch(n_items: int, *, override: bool | None = None) -> bool:
    """True when batch is enabled and ``n_items`` meets the min threshold."""
    if not batch_enabled(override=override):
        return False
    return n_items >= batch_min_items()


def _client(api_key: str | None = None):
    from openai import OpenAI

    return OpenAI(api_key=api_key or require_openai_api_key())


def _build_jsonl(lines: list[dict[str, Any]]) -> bytes:
    buf = io.BytesIO()
    for row in lines:
        buf.write(json.dumps(row, ensure_ascii=False).encode("utf-8"))
        buf.write(b"\n")
    return buf.getvalue()


def submit_and_await_batch(
    lines: list[dict[str, Any]],
    *,
    endpoint: BatchEndpoint,
    api_key: str | None = None,
    poll_seconds: float | None = None,
    completion_window: str | None = None,
    timeout_seconds: float | None = None,
    client: Any | None = None,
) -> BatchJobResult:
    """Upload JSONL, create batch, poll until terminal, return parsed results.

    Each ``lines`` entry must already be a valid Batch request object
    (``custom_id``, ``method``, ``url``, ``body``).
    """
    if not lines:
        return BatchJobResult(
            batch_id="",
            endpoint=endpoint,
            n_requests=0,
            n_succeeded=0,
            n_failed=0,
            results_by_custom_id={},
            errors_by_custom_id={},
        )

    settings = get_settings()
    poll = (
        float(poll_seconds)
        if poll_seconds is not None
        else float(settings.openai_batch_poll_seconds)
    )
    window = completion_window or settings.openai_batch_completion_window
    timeout = (
        float(timeout_seconds)
        if timeout_seconds is not None
        else float(settings.openai_batch_timeout_seconds)
    )

    openai_client = client or _client(api_key)
    payload = _build_jsonl(lines)
    uploaded = openai_client.files.create(
        file=("batch_input.jsonl", payload),
        purpose="batch",
    )
    batch = openai_client.batches.create(
        input_file_id=uploaded.id,
        endpoint=endpoint,
        completion_window=window,
    )

    deadline = time.monotonic() + timeout
    terminal = {"completed", "failed", "expired", "cancelled", "canceled"}
    while True:
        batch = openai_client.batches.retrieve(batch.id)
        status = getattr(batch, "status", None) or ""
        if status in terminal:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"OpenAI Batch {batch.id} still {status!r} after {timeout:.0f}s; "
                "raise OPENAI_BATCH_TIMEOUT_SECONDS or fall back to sync "
                "(OPENAI_USE_BATCH=0)"
            )
        time.sleep(poll)

    results: dict[str, Any] = {}
    errors: dict[str, str] = {}

    error_file_id = getattr(batch, "error_file_id", None)
    if error_file_id:
        err_raw = openai_client.files.content(error_file_id).text
        for line in err_raw.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            cid = str(row.get("custom_id") or "")
            err = row.get("response") or row.get("error") or row
            errors[cid] = json.dumps(err) if not isinstance(err, str) else err

    output_file_id = getattr(batch, "output_file_id", None)
    if output_file_id:
        out_raw = openai_client.files.content(output_file_id).text
        for line in out_raw.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            cid = str(row.get("custom_id") or "")
            resp = row.get("response") or {}
            status_code = resp.get("status_code")
            body = resp.get("body")
            if status_code and int(status_code) >= 400:
                errors[cid] = json.dumps(body) if body is not None else f"HTTP {status_code}"
            else:
                results[cid] = body

    if status != "completed" and not results:
        raise RuntimeError(
            f"OpenAI Batch {batch.id} ended with status={status!r} "
            f"(errors={len(errors)})"
        )

    return BatchJobResult(
        batch_id=str(batch.id),
        endpoint=endpoint,
        n_requests=len(lines),
        n_succeeded=len(results),
        n_failed=len(errors),
        results_by_custom_id=results,
        errors_by_custom_id=errors,
    )


def embed_texts_batch(
    texts: list[str],
    *,
    model: str | None = None,
    api_key: str | None = None,
    client: Any | None = None,
    poll_seconds: float | None = None,
    timeout_seconds: float | None = None,
) -> list[list[float]]:
    """Embed many texts via Batch API (``/v1/embeddings``). Preserves order."""
    if not texts:
        return []
    settings = get_settings()
    model_name = model or settings.openai_embedding_model
    lines: list[dict[str, Any]] = []
    # Map custom_id → slice of original indices covered by that request.
    slices: list[tuple[str, int, int]] = []
    for start in range(0, len(texts), _EMBED_INPUT_CHUNK):
        end = min(start + _EMBED_INPUT_CHUNK, len(texts))
        cid = f"emb-{start:06d}"
        slices.append((cid, start, end))
        lines.append(
            {
                "custom_id": cid,
                "method": "POST",
                "url": "/v1/embeddings",
                "body": {"model": model_name, "input": texts[start:end]},
            }
        )

    job = submit_and_await_batch(
        lines,
        endpoint="/v1/embeddings",
        api_key=api_key,
        client=client,
        poll_seconds=poll_seconds,
        timeout_seconds=timeout_seconds,
    )
    if job.errors_by_custom_id and len(job.results_by_custom_id) < len(lines):
        detail = "; ".join(
            f"{k}: {v[:200]}" for k, v in list(job.errors_by_custom_id.items())[:3]
        )
        raise RuntimeError(
            f"Batch embed incomplete: {job.n_succeeded}/{job.n_requests} ok — {detail}"
        )

    out: list[list[float] | None] = [None] * len(texts)
    for cid, start, end in slices:
        body = job.results_by_custom_id.get(cid)
        if body is None:
            raise RuntimeError(f"Batch embed missing result for {cid}")
        data = body.get("data") or []
        ordered = sorted(data, key=lambda d: int(d.get("index", 0)))
        if len(ordered) != (end - start):
            raise RuntimeError(
                f"Batch embed count mismatch for {cid}: "
                f"got {len(ordered)} expected {end - start}"
            )
        for offset, item in enumerate(ordered):
            out[start + offset] = list(item["embedding"])

    if any(v is None for v in out):
        raise RuntimeError("Batch embed left gaps in output vectors")
    return out  # type: ignore[return-value]


def chat_completions_batch(
    requests: list[dict[str, Any]],
    *,
    api_key: str | None = None,
    client: Any | None = None,
    poll_seconds: float | None = None,
    timeout_seconds: float | None = None,
) -> dict[str, str]:
    """Run many chat.completions via Batch API.

    Each item in ``requests`` needs:
      - ``custom_id`` (str)
      - ``body`` (dict) — same fields as ``chat.completions.create``
        (``model``, ``messages``, …). ``url`` is fixed to ``/v1/chat/completions``.

    Returns ``custom_id → message content`` (empty string if missing).
    """
    if not requests:
        return {}
    lines = [
        {
            "custom_id": str(r["custom_id"]),
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": r["body"],
        }
        for r in requests
    ]
    job = submit_and_await_batch(
        lines,
        endpoint="/v1/chat/completions",
        api_key=api_key,
        client=client,
        poll_seconds=poll_seconds,
        timeout_seconds=timeout_seconds,
    )
    out: dict[str, str] = {}
    for cid, body in job.results_by_custom_id.items():
        choices = (body or {}).get("choices") or []
        if not choices:
            out[cid] = ""
            continue
        msg = choices[0].get("message") or {}
        out[cid] = (msg.get("content") or "").strip()
    for cid, err in job.errors_by_custom_id.items():
        if cid not in out:
            raise RuntimeError(f"Batch chat failed for {cid}: {err[:300]}")
    missing = [str(r["custom_id"]) for r in requests if str(r["custom_id"]) not in out]
    if missing:
        raise RuntimeError(f"Batch chat missing results for: {', '.join(missing[:5])}")
    return out
