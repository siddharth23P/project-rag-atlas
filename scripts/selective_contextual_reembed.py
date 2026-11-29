"""E5: selective Anthropic-style contextual re-embed for stubborn docs only.

Prepends ``chunk_context`` (generating if missing) to chunk text, re-embeds, and
``update_vectors`` dense only for those point ids. Scope tightly with --doc-id.

Usage:
  python -m scripts.selective_contextual_reembed --doc-id arxiv:2211.09110
  python -m scripts.selective_contextual_reembed --doc-id url:dynamo-sosp07 --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client.http import models as qm

load_dotenv()

from rag.config import get_settings
from rag.ingest.embed import embed_texts, require_openai_api_key
from rag.retrieve.qdrant_ops import (
    VECTOR_NAME,
    build_filter,
    ensure_collection,
    get_qdrant_client,
)

# Reuse situating prompt from chunk_context backfill when needed.
from scripts.backfill_chunk_context import _situate


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--doc-id", action="append", required=True)
    p.add_argument("--chunk-strategy-id", default="agentic_v1_c1000_o0_std")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    settings = get_settings()
    require_openai_api_key()
    oai = OpenAI(api_key=settings.openai_api_key)
    client = get_qdrant_client()
    collection = settings.qdrant_collection
    print(f"collection={collection} ensure={ensure_collection(client, name=collection)}")

    scanned = 0
    updated = 0
    embed_calls = 0

    for doc_id in args.doc_id:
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
                collection_name=collection,
                scroll_filter=qfilter,
                limit=batch,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            if not points:
                break

            texts: list[str] = []
            ids: list[Any] = []
            payload_updates: list[tuple[Any, dict[str, Any]]] = []
            for pt in points:
                scanned += 1
                payload = dict(pt.payload or {})
                text = str(payload.get("text") or "")
                ctx = str(payload.get("chunk_context") or "").strip()
                if not ctx and not args.dry_run:
                    ctx = _situate(
                        title=str(payload.get("title") or ""),
                        text=text,
                        section_path=(
                            str(payload["section_path"])
                            if payload.get("section_path")
                            else None
                        ),
                        client=oai,
                        model=settings.openai_chat_model,
                    )
                    payload_updates.append((pt.id, {"chunk_context": ctx}))
                contextual = f"{ctx}\n\n{text}" if ctx else text
                texts.append(contextual)
                ids.append(pt.id)

            if args.dry_run:
                updated += len(ids)
                print(
                    f"doc={doc_id} scanned={scanned} would_reembed={updated}",
                    flush=True,
                )
            else:
                for pid, pl in payload_updates:
                    client.set_payload(
                        collection_name=collection, payload=pl, points=[pid]
                    )
                vectors = embed_texts(texts)
                embed_calls += len(vectors)
                point_vecs = [
                    qm.PointVectors(id=pid, vector={VECTOR_NAME: vec})
                    for pid, vec in zip(ids, vectors, strict=True)
                ]
                client.update_vectors(collection_name=collection, points=point_vecs)
                updated += len(point_vecs)
                print(
                    f"doc={doc_id} scanned={scanned} updated={updated} "
                    f"embed_calls={embed_calls}",
                    flush=True,
                )
            if offset is None:
                break
        if args.limit and scanned >= args.limit:
            break

    print(
        json.dumps(
            {
                "collection": collection,
                "doc_ids": args.doc_id,
                "scanned": scanned,
                "updated": updated,
                "embed_calls": embed_calls,
                "dry_run": args.dry_run,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
