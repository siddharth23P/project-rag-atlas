"""Backfill payload ``special_tokens`` on research_chunks_v1 (C1 lexical).

No dense re-embed. Safe to re-run (idempotent set_payload).

Prefer Mac/shared Qdrant (QDRANT_URL). Snapshot the collection first.

Usage:
  python -m scripts.backfill_special_tokens
  python -m scripts.backfill_special_tokens --doc-id arxiv:2309.17453
  python -m scripts.backfill_special_tokens --dry-run --limit 100
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from rag.config import get_settings
from rag.retrieve.qdrant_ops import (
    PAYLOAD_INDEXES,
    build_filter,
    ensure_collection,
    get_qdrant_client,
)
from rag.retrieve.special_tokens import extract_special_tokens


def _extract_from_payload(payload: dict[str, Any]) -> list[str]:
    title = payload.get("title") or ""
    text = payload.get("text") or ""
    return extract_special_tokens(f"{title}\n{text}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--doc-id", default=None, help="Optional doc_id scope")
    p.add_argument(
        "--chunk-strategy-id",
        default=None,
        help="Optional strategy filter (default: all strategies)",
    )
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--limit", type=int, default=0, help="Max points (0 = all)")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Extract + count only; do not set_payload",
    )
    args = p.parse_args(argv)

    settings = get_settings()
    client = get_qdrant_client()
    collection = settings.qdrant_collection
    status = ensure_collection(client, name=collection)
    print(f"collection={collection} ensure={status}")

    # Ensure special_tokens index exists even if ensure_collection ran on older code.
    info = client.get_collection(collection)
    existing = set((info.payload_schema or {}).keys())
    if "special_tokens" not in existing:
        from qdrant_client.http import models as qm

        schema = dict(PAYLOAD_INDEXES)["special_tokens"]
        client.create_payload_index(
            collection_name=collection,
            field_name="special_tokens",
            field_schema=schema,
        )
        print("created payload index: special_tokens")

    qfilter = build_filter(
        doc_id=args.doc_id,
        chunk_strategy_id=args.chunk_strategy_id,
    )

    updated = 0
    scanned = 0
    unchanged = 0
    offset: Any = None
    while True:
        if args.limit and scanned >= args.limit:
            break
        batch = args.batch_size
        if args.limit:
            batch = min(batch, args.limit - scanned)
        points, offset = client.scroll(
            collection_name=collection,
            scroll_filter=qfilter,
            limit=batch,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        if not points:
            break

        payload_updates: list[tuple[Any, dict[str, Any]]] = []
        for pt in points:
            scanned += 1
            payload = dict(pt.payload or {})
            tokens = _extract_from_payload(payload)
            prev = list(payload.get("special_tokens") or [])
            if prev == tokens:
                unchanged += 1
                continue
            payload_updates.append((pt.id, {"special_tokens": tokens}))

        if payload_updates and not args.dry_run:
            # set_payload per point (qdrant-client batch helper varies by version)
            for pid, pl in payload_updates:
                client.set_payload(
                    collection_name=collection,
                    payload=pl,
                    points=[pid],
                )
            updated += len(payload_updates)
        elif payload_updates:
            updated += len(payload_updates)

        print(
            f"scanned={scanned} pending_or_updated={updated} unchanged={unchanged}",
            flush=True,
        )
        if offset is None:
            break

    import json

    summary = {
        "collection": collection,
        "doc_id": args.doc_id,
        "chunk_strategy_id": args.chunk_strategy_id,
        "scanned": scanned,
        "updated": updated,
        "unchanged": unchanged,
        "dry_run": args.dry_run,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
