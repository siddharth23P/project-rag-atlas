"""Backfill Anthropic-style situating ``chunk_context`` payload (E4).

LLM generates a short situating blurb per chunk; ``set_payload`` only — no dense
re-embed. Prefer scoping with --doc-id (small-set experiments).

Usage:
  python -m scripts.backfill_chunk_context --doc-id arxiv:2211.09110
  python -m scripts.backfill_chunk_context --doc-id url:dynamo-sosp07 --limit 20 --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

from rag.config import get_settings
from rag.ingest.embed import require_openai_api_key
from rag.retrieve.qdrant_ops import build_filter, ensure_collection, get_qdrant_client
from rag.retrieve.special_tokens import extract_special_tokens

_SITUATE_SYSTEM = (
    "You write a short situating context for a chunk from a research paper or "
    "technical document so a retrieval system can understand it out of context. "
    "Return 1-2 sentences (≤100 tokens). Mention the document/topic and what "
    "this chunk specifically covers. No quotes of the whole chunk. Plain text only."
)


def _situate(
    *,
    title: str,
    text: str,
    section_path: str | None,
    client: OpenAI,
    model: str,
) -> str:
    user = (
        f"Document title: {title or '(unknown)'}\n"
        f"Section: {section_path or '(none)'}\n"
        f"Chunk:\n{text[:3500]}\n"
    )
    resp = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": _SITUATE_SYSTEM},
            {"role": "user", "content": user},
        ],
    )
    return (resp.choices[0].message.content or "").strip()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--doc-id", action="append", required=True)
    p.add_argument("--chunk-strategy-id", default="agentic_v1_c1000_o0_std")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--enrich-specials",
        action="store_true",
        help="Also merge specials extracted from chunk_context into special_tokens",
    )
    p.add_argument("--skip-existing", action="store_true", default=True)
    p.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing chunk_context",
    )
    args = p.parse_args(argv)

    settings = get_settings()
    api_key = require_openai_api_key()
    oai = OpenAI(api_key=api_key)
    client = get_qdrant_client()
    collection = settings.qdrant_collection
    print(f"collection={collection} ensure={ensure_collection(client, name=collection)}")

    scanned = 0
    updated = 0
    skipped = 0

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
            for pt in points:
                scanned += 1
                payload = dict(pt.payload or {})
                existing = str(payload.get("chunk_context") or "").strip()
                if existing and not args.force:
                    skipped += 1
                    continue
                title = str(payload.get("title") or "")
                text = str(payload.get("text") or "")
                section = payload.get("section_path")
                if args.dry_run:
                    updated += 1
                    continue
                ctx = _situate(
                    title=title,
                    text=text,
                    section_path=str(section) if section else None,
                    client=oai,
                    model=settings.openai_chat_model,
                )
                pl: dict[str, Any] = {"chunk_context": ctx}
                if args.enrich_specials and ctx:
                    prev = list(payload.get("special_tokens") or [])
                    extra = extract_special_tokens(f"{title}\n{ctx}")
                    merged: list[str] = []
                    seen: set[str] = set()
                    for tok in prev + extra:
                        t = str(tok).casefold()
                        if t in seen:
                            continue
                        seen.add(t)
                        merged.append(str(tok))
                    pl["special_tokens"] = merged[:64]
                client.set_payload(
                    collection_name=collection,
                    payload=pl,
                    points=[pt.id],
                )
                updated += 1
            print(
                f"doc={doc_id} scanned={scanned} updated={updated} skipped={skipped}",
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
                "skipped": skipped,
                "dry_run": args.dry_run,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
