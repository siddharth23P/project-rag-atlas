"""python -m rag.ingest [--arxiv-id 1706.03762]"""

from __future__ import annotations

import argparse
import json

from rag.ingest.pipeline import run_ingest, run_ingest_langgraph
from rag.models.document_meta import PaperType

ATTENTION_ARXIV = "1706.03762"
# Default seed topics/type for Attention; override via --topics / --paper-type for Wave E+.
SEED_TOPICS = ["transformers", "attention"]
SEED_TYPE = PaperType.foundational


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fetch arXiv PDF and write DocumentMeta.v1")
    p.add_argument("--arxiv-id", default=ATTENTION_ARXIV)
    p.add_argument("--langgraph", action="store_true")
    p.add_argument("--no-seed-topics", action="store_true")
    p.add_argument(
        "--topics",
        default=None,
        help="Comma-separated topic tags from the controlled vocab (overrides Attention defaults).",
    )
    p.add_argument(
        "--paper-type",
        default=None,
        choices=[t.value for t in PaperType],
        help="DocumentMeta paper_type (default: foundational when seeding topics).",
    )
    args = p.parse_args(argv)

    if args.no_seed_topics:
        topics = None
        paper_type = PaperType(args.paper_type) if args.paper_type else None
    elif args.topics is not None:
        topics = [t.strip() for t in args.topics.split(",") if t.strip()]
        paper_type = PaperType(args.paper_type) if args.paper_type else SEED_TYPE
    else:
        topics = SEED_TOPICS
        paper_type = PaperType(args.paper_type) if args.paper_type else SEED_TYPE
    runner = run_ingest_langgraph if args.langgraph else run_ingest
    state = runner(args.arxiv_id, seed_topics=topics, seed_paper_type=paper_type)

    assert state.meta is not None
    print(
        json.dumps(
            {
                "doc_id": state.doc_id,
                "title": state.meta.title,
                "pdf_path": str(state.pdf_path),
                "meta_path": str(state.meta_path),
                "receipt_path": str(state.receipt_path),
                "pdf_sha256": state.pdf_sha256,
                "page_count": state.pages,
                "needs_human_edit": state.meta.needs_human_edit,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
