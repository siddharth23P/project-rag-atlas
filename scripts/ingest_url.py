"""Fetch allowlisted HTTPS doc seeds and write DocumentMeta.v1 (source=url).

Usage:
  python -m scripts.ingest_url --slug pydantic-docs
"""

from __future__ import annotations

import argparse
import json
import sys

from dotenv import load_dotenv

load_dotenv()

from rag.ingest.url_pipeline import run_url_ingest
from rag.ingest.url_seeds import URL_SEEDS


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--slug",
        required=True,
        choices=sorted(URL_SEEDS.keys()),
        help="Bounded seed pack (no open crawl).",
    )
    args = p.parse_args(argv)
    spec = URL_SEEDS[args.slug]
    state = run_url_ingest(
        slug=spec.slug,
        seed_urls=list(spec.seed_urls),
        title=spec.title,
        source_url=spec.source_url,
        abstract=spec.abstract,
        authors=list(spec.authors),
        seed_topics=list(spec.topics),
        seed_paper_type=spec.paper_type,
    )
    assert state.meta is not None
    print(
        json.dumps(
            {
                "doc_id": state.doc_id,
                "title": state.meta.title,
                "source": state.meta.source.value,
                "source_url": str(state.meta.source_url),
                "text_path": str(state.text_path),
                "meta_path": str(state.meta_path),
                "receipt_path": str(state.receipt_path),
                "content_sha256": state.content_sha256,
                "seed_pages": state.pages,
                "topics": state.meta.topics,
                "needs_human_edit": state.meta.needs_human_edit,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
