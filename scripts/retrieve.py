"""Retrieve top-k chunks with optional metadata filters.

Usage:
  python -m scripts.retrieve --query "What is multi-head attention?" --doc-id arxiv:1706.03762
  python -m scripts.retrieve --query "Transformer" --topics transformers,attention -k 5
"""

from __future__ import annotations

import argparse
import json
import sys

from dotenv import load_dotenv

load_dotenv()

from rag.ingest.embed import MissingOpenAIKeyError
from rag.retrieve.search import retrieve


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Embed query + filtered Qdrant search")
    p.add_argument("--query", required=True)
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--doc-id", default=None)
    p.add_argument(
        "--topics",
        default=None,
        help="Comma-separated topic filters (MatchAny)",
    )
    p.add_argument("--paper-type", default=None)
    p.add_argument("--chunk-strategy-id", default=None)
    args = p.parse_args(argv)

    topics = [t.strip() for t in args.topics.split(",") if t.strip()] if args.topics else None
    try:
        hits = retrieve(
            args.query,
            k=args.k,
            doc_id=args.doc_id,
            topics=topics,
            paper_type=args.paper_type,
            chunk_strategy_id=args.chunk_strategy_id,
        )
    except MissingOpenAIKeyError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2

    slim = [
        {
            "score": h["score"],
            "chunk_id": h["chunk_id"],
            "doc_id": h["doc_id"],
            "ordinal": h["ordinal"],
            "topics": h["topics"],
            "chunk_strategy_id": h["chunk_strategy_id"],
            "text_preview": h["text_preview"],
        }
        for h in hits
    ]
    print(json.dumps({"query": args.query, "k": args.k, "hits": slim}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
