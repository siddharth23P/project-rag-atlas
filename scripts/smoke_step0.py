"""Step 0 smoke: create empty Qdrant collection + one Langfuse hello span.

Prereqs:
  docker compose up -d
  cp .env.example .env   # local Langfuse init keys already match defaults
  pip install -e .

Run:
  python -m scripts.smoke_step0
"""

from __future__ import annotations

import sys
import time

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from rag.config import get_settings

# Payload indexes planned in phase-1-techniques-research.md §4
PAYLOAD_INDEXES: list[tuple[str, qm.PayloadSchemaType]] = [
    ("doc_id", qm.PayloadSchemaType.KEYWORD),
    ("topics", qm.PayloadSchemaType.KEYWORD),
    ("paper_type", qm.PayloadSchemaType.KEYWORD),
    ("chunk_strategy_id", qm.PayloadSchemaType.KEYWORD),
    ("published_date", qm.PayloadSchemaType.DATETIME),
    ("embed_model", qm.PayloadSchemaType.KEYWORD),
    ("special_tokens", qm.PayloadSchemaType.KEYWORD),
]


def ensure_collection(client: QdrantClient, name: str, dim: int) -> str:
    """Create dense collection + payload indexes if missing. Returns status string."""
    existing = {c.name for c in client.get_collections().collections}
    if name in existing:
        return f"exists:{name}"

    client.create_collection(
        collection_name=name,
        vectors_config={
            "dense": qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
        },
    )
    for field_name, schema in PAYLOAD_INDEXES:
        client.create_payload_index(
            collection_name=name,
            field_name=field_name,
            field_schema=schema,
        )
    return f"created:{name}"


def emit_langfuse_hello() -> str:
    """Emit one hello span under a smoke trace; flush so it lands in local Langfuse."""
    settings = get_settings()
    if not settings.langfuse_tracing_enabled:
        return "skipped:LANGFUSE_TRACING_ENABLED=false"
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        raise RuntimeError(
            "LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are required "
            "(see .env.example; docker-compose init keys match defaults)."
        )

    from langfuse import Langfuse

    lf = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
    )

    # Prefer v3-style context manager when present; else Langfuse v2 trace/span API.
    if hasattr(lf, "start_as_current_span"):
        with lf.start_as_current_span(
            name="hello",
            metadata={"run_type": "smoke", "step": "0"},
        ) as span:
            span.update(output={"message": "hello from project-rag-atlas step 0"})
    elif hasattr(lf, "start_span"):
        span = lf.start_span(name="hello")
        span.update(metadata={"run_type": "smoke", "step": "0"})
        span.end()
    else:
        trace = lf.trace(
            name="step0-smoke",
            metadata={"run_type": "smoke", "step": "0"},
            input={"ping": True},
            output={"message": "hello from project-rag-atlas step 0"},
            tags=["smoke", "step0"],
        )
        span = trace.span(
            name="hello",
            input={"ping": True},
            output={"message": "hello from project-rag-atlas step 0"},
            metadata={"run_type": "smoke", "step": "0"},
        )
        span.end()

    lf.flush()
    return "ok:hello"


def main() -> int:
    settings = get_settings()
    print(f"Qdrant → {settings.qdrant_url}  collection={settings.qdrant_collection}")
    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
        timeout=30,
        check_compatibility=False,
    )

    last_err: Exception | None = None
    for attempt in range(1, 13):
        try:
            status = ensure_collection(
                client, settings.qdrant_collection, settings.embedding_dim
            )
            print(f"collection: {status}")
            info = client.get_collection(settings.qdrant_collection)
            print(f"points_count: {info.points_count}")
            last_err = None
            break
        except Exception as exc:  # noqa: BLE001 — smoke retries transient docker boot
            last_err = exc
            print(f"qdrant attempt {attempt}/12 failed: {exc}")
            time.sleep(5)
    if last_err is not None:
        print(f"ERROR: Qdrant smoke failed: {last_err}", file=sys.stderr)
        return 1

    print(f"Langfuse → {settings.langfuse_host}")
    try:
        result = emit_langfuse_hello()
        print(f"langfuse: {result}")
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: Langfuse smoke failed: {exc}", file=sys.stderr)
        return 1

    print("Step 0 smoke OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
