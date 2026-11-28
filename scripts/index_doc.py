"""Index one DocumentMeta PDF into Qdrant (chunk → embed → upsert).

Usage:
  python -m scripts.index_doc --doc-id arxiv:1706.03762
  python -m scripts.index_doc --doc-id arxiv:1706.03762 --strategy agentic --chunk-size 1000
  # Formal approved-gold @k (matches integrity lock + coverage chunks):
  python -m scripts.index_doc --doc-id arxiv:1706.03762 --from-lock
  # Re-embed even if shared Qdrant already has this doc_id:
  python -m scripts.index_doc --doc-id arxiv:1706.03762 --from-lock --force
"""

from __future__ import annotations

import argparse
import json
import sys

from dotenv import load_dotenv

load_dotenv()

from rag.ingest.index_pipeline import run_index
from rag.models.chunk import ChunkConfig, ChunkStrategy


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Chunk + embed + upsert one doc into Qdrant")
    p.add_argument("--doc-id", default="arxiv:1706.03762")
    p.add_argument(
        "--strategy",
        default="agentic",
        choices=[s.value for s in ChunkStrategy],
    )
    p.add_argument("--chunk-size", type=int, default=1000)
    p.add_argument("--overlap", type=int, default=0)
    p.add_argument("--min-chunk-chars", type=int, default=40)
    p.add_argument(
        "--from-lock",
        action="store_true",
        default=False,
        help=(
            "Upsert tracked data/eval/locks snapshot for this strategy "
            "(formal @k; no live agentic chat split)."
        ),
    )
    p.add_argument(
        "--batch",
        action="store_true",
        default=False,
        help=(
            "Embed via OpenAI Batch API (~50%% cheaper, ≤24h). Also set "
            "OPENAI_USE_BATCH=1. Prefer for multi-doc --from-lock; omit for smoke."
        ),
    )
    p.add_argument(
        "--force",
        action="store_true",
        default=False,
        help=(
            "Re-embed/replace even when shared Qdrant already has points for "
            "this doc_id + chunk_strategy_id + embed_model (default: skip)."
        ),
    )
    args = p.parse_args(argv)

    config = ChunkConfig(
        strategy=ChunkStrategy(args.strategy),
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        min_chunk_chars=args.min_chunk_chars,
    )
    lock_note = " [from-lock]" if args.from_lock else ""
    batch_note = " [batch]" if args.batch else ""
    force_note = " [force]" if args.force else ""
    print(
        f"Indexing {args.doc_id} with {config.strategy_id()}"
        f"{lock_note}{batch_note}{force_note} …"
    )
    try:
        result = run_index(
            args.doc_id,
            config=config,
            use_locked_chunks=args.from_lock,
            use_batch=True if args.batch else None,
            force=args.force,
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    summary = {
        "doc_id": result.doc_id,
        "chunk_strategy_id": result.chunk_strategy_id,
        "chunk_count": result.chunk_count,
        "points_upserted": result.points_upserted,
        "collection_points": result.collection_points,
        "meta_path": str(result.meta_path),
        "blocked": result.blocked,
        "skipped": result.skipped,
        "skip_reason": result.skip_reason,
    }
    print(json.dumps(summary, indent=2))
    if result.blocked:
        print(
            "\nBLOCKED: OPENAI_API_KEY missing — full path implemented; "
            "no vectors were faked. Set the key and re-run to upsert/search.",
            file=sys.stderr,
        )
        return 2
    if result.skipped:
        print(f"Index skipped — {result.skip_reason}")
        return 0
    print("Index OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
