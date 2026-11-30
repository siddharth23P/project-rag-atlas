"""Reachability checks for Qdrant + Langfuse."""

from __future__ import annotations

from urllib.error import URLError
from urllib.request import urlopen

from rag.config import get_settings
from rag.retrieve.qdrant_ops import collection_point_count, get_qdrant_client

from backend.schemas import HealthResponse, HealthServiceStatus


def _langfuse_ok(host: str, timeout: float = 2.0) -> HealthServiceStatus:
    url = f"{host.rstrip('/')}/api/public/health"
    try:
        with urlopen(url, timeout=timeout) as resp:
            code = getattr(resp, "status", 200)
            if 200 <= code < 300:
                return HealthServiceStatus(ok=True, detail=f"HTTP {code}")
            return HealthServiceStatus(ok=False, detail=f"HTTP {code}")
    except (URLError, OSError, TimeoutError) as exc:
        return HealthServiceStatus(ok=False, detail=str(exc) or exc.__class__.__name__)


def _qdrant_ok(collection: str) -> tuple[HealthServiceStatus, int | None]:
    try:
        client = get_qdrant_client()
        # Light ping — list collections then read point count.
        _ = client.get_collections()
        points = collection_point_count(collection=collection)
        return HealthServiceStatus(ok=True, detail="reachable"), points
    except Exception as exc:  # noqa: BLE001 — surface any client/network error
        return HealthServiceStatus(ok=False, detail=str(exc) or exc.__class__.__name__), None


def check_health() -> HealthResponse:
    settings = get_settings()
    collection = settings.qdrant_collection
    qdrant, points = _qdrant_ok(collection)
    langfuse = _langfuse_ok(settings.langfuse_host)

    if qdrant.ok and langfuse.ok:
        status = "ok"
    elif qdrant.ok or langfuse.ok:
        status = "degraded"
    else:
        status = "down"

    return HealthResponse(
        status=status,
        qdrant=qdrant,
        langfuse=langfuse,
        collection=collection,
        collection_points=points,
    )
