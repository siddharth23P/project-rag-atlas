#!/usr/bin/env python3
"""Fetch curated LangChain Python docs seed (source=url).

Thin wrapper around ``scripts.ingest_url`` / ``rag.ingest.url_seeds``.

Usage:
  python -m scripts.fetch_langchain_docs
  python -m scripts.ingest_url --slug langchain-python-docs
"""

from __future__ import annotations

import sys

from scripts.ingest_url import main as ingest_main


def main(argv: list[str] | None = None) -> int:
    args = list(argv) if argv is not None else sys.argv[1:]
    if not any(a == "--slug" or a.startswith("--slug=") for a in args):
        args = ["--slug", "langchain-python-docs", *args]
    return ingest_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
