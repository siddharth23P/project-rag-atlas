"""Backfill C2 specials-only sparse sidecar ``research_chunks_v1_lexical``.

Qdrant 1.13 cannot add sparse vectors onto the existing dense-only
``research_chunks_v1`` collection, so we mirror point ids into a sparse-only
sidecar and fuse at query time. Dense vectors on the main collection are
untouched (no re-embed).

Usage:
  python -m scripts.backfill_sparse_specials
  python -m scripts.backfill_sparse_specials --doc-id arxiv:2309.17453
  python -m scripts.backfill_sparse_specials --dry-run --limit 100
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from dotenv import load_dotenv
from qdrant_client.http import models as qm

load_dotenv()

from rag.config import get_settings
from rag.retrieve.qdrant_ops import (
    build_filter,
    ensure_collection,
    ensure_sparse_sidecar,
    get_qdrant_client,
)
from rag.retrieve.sparse_specials import sparse_from_payload


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--doc-id", action="append", default=None, help="Repeatable doc_id")
    p.add_argument("--chunk-strategy-id", default=None)
    p.add_argument("--sparse-name", default=None)
    p.add_argument("--sparse-collection", default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--limit", type=int, default=0, help="Max points (0 = all)")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    settings = get_settings()
    client = get_qdrant_client()
    source = settings.qdrant_collection
    sparse_name = args.sparse_name or settings.retrieve_sparse_name
    sparse_collection = args.sparse_collection or settings.retrieve_sparse_collection
    status = ensure_collection(client, name=source)
    sparse_status = ensure_sparse_sidecar(
        client, collection=sparse_collection, sparse_name=sparse_name
    )
    print(
        f"source={source} ensure={status} "
        f"sidecar={sparse_collection} sparse={sparse_status}"
    )

    doc_ids: list[str | None]
    if args.doc_id:
        doc_ids = list(args.doc_id)
    else:
        doc_ids = [None]

    updated = 0
    scanned = 0
    skipped_empty = 0

    for doc_id in doc_ids:
        qfilter = build_filter(
            doc_id=doc_id,
            chunk_strategy_id=args.chunk_strategy_id,
        )
        offset: Any = None
        while True:
            if args.limit and scanned >= args.limit:
                break
            batch = args.batch_size
            if args.limit:
                batch = min(batch, args.limit - scanned)
            points, offset = client.scroll(
                collection_name=source,
                scroll_filter=qfilter,
                limit=batch,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            if not points:
                break

            upserts: list[qm.PointStruct] = []
            for pt in points:
                scanned += 1
                payload = dict(pt.payload or {})
                sparse = sparse_from_payload(payload)
                if sparse is None:
                    skipped_empty += 1
                    continue
                # Keep filterable payload fields only (mirror enough for formal @k).
                lean = {
                    "chunk_id": payload.get("chunk_id"),
                    "doc_id": payload.get("doc_id"),
                    "ordinal": payload.get("ordinal"),
                    "title": payload.get("title"),
                    "topics": payload.get("topics"),
                    "paper_type": payload.get("paper_type"),
                    "chunk_strategy_id": payload.get("chunk_strategy_id"),
                    "embed_model": payload.get("embed_model"),
                    "special_tokens": payload.get("special_tokens") or [],
                    "text": payload.get("text"),
                    "chunk_context": payload.get("chunk_context"),
                }
                upserts.append(
                    qm.PointStruct(
                        id=pt.id,
                        vector={sparse_name: sparse},
                        payload=lean,
                    )
                )

            if upserts and not args.dry_run:
                client.upsert(collection_name=sparse_collection, points=upserts)
                updated += len(upserts)
            elif upserts:
                updated += len(upserts)

            print(
                f"doc={doc_id} scanned={scanned} updated={updated} "
                f"skipped_empty={skipped_empty}",
                flush=True,
            )
            if offset is None:
                break
        if args.limit and scanned >= args.limit:
            break

    summary = {
        "source": source,
        "sparse_collection": sparse_collection,
        "sparse_name": sparse_name,
        "doc_ids": args.doc_id,
        "chunk_strategy_id": args.chunk_strategy_id,
        "scanned": scanned,
        "updated": updated,
        "skipped_empty": skipped_empty,
        "dry_run": args.dry_run,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
