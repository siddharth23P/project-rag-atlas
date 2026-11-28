"""Thin Langfuse v2 helpers (local Docker). No-op when keys missing, tracing off, or host down."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator
from urllib.error import URLError
from urllib.request import urlopen

from rag.config import get_settings

_host_ok_cache: bool | None = None


def _langfuse_host_reachable(host: str, timeout: float = 1.5) -> bool:
    global _host_ok_cache
    if _host_ok_cache is not None:
        return _host_ok_cache
    try:
        with urlopen(f"{host.rstrip('/')}/api/public/health", timeout=timeout) as resp:
            _host_ok_cache = 200 <= getattr(resp, "status", 200) < 300
    except (URLError, OSError, TimeoutError):
        _host_ok_cache = False
    return _host_ok_cache


def get_langfuse():
    """Return a Langfuse client or None when tracing is disabled / unconfigured / down."""
    settings = get_settings()
    if not settings.langfuse_tracing_enabled:
        return None
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        return None
    if not _langfuse_host_reachable(settings.langfuse_host):
        return None
    from langfuse import Langfuse

    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
    )


@contextmanager
def traced_span(
    name: str,
    *,
    trace_name: str | None = None,
    metadata: dict[str, Any] | None = None,
    input: Any | None = None,
    tags: list[str] | None = None,
) -> Iterator[Any]:
    """Yield a span-like object with `.update(output=...)` / end on exit.

    When Langfuse is unavailable, yields a no-op stub so call sites stay clean.
    """
    meta = dict(metadata or {})
    try:
        lf = get_langfuse()
    except Exception:  # noqa: BLE001
        lf = None

    if lf is None:
        yield _NoopSpan()
        return

    try:
        trace = lf.trace(
            name=trace_name or name,
            metadata=meta,
            input=input,
            tags=tags or [],
        )
        span = trace.span(name=name, metadata=meta, input=input)
    except Exception:  # noqa: BLE001 — never block ingest on observability
        yield _NoopSpan()
        return

    try:
        yield span
    finally:
        try:
            span.end()
            lf.flush()
        except Exception:  # noqa: BLE001
            pass


class _NoopSpan:
    def update(self, **kwargs: Any) -> None:  # noqa: ANN003
        return None

    def end(self) -> None:
        return None
