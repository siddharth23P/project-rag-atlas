"""Ingest an allowlisted OA PDF seed (source=url DocumentMeta.v1).

Usage:
  python -m scripts.ingest_oa_pdf --slug orca-osdi22
"""

from __future__ import annotations

import argparse
import json
import sys

from rag.ingest.oa_pdf_pipeline import run_ingest_oa_pdf
from rag.ingest.oa_pdf_seeds import OA_PDF_SEEDS


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--slug",
        required=True,
        choices=sorted(OA_PDF_SEEDS.keys()),
        help="OA PDF seed slug (see rag/ingest/oa_pdf_seeds.py)",
    )
    args = p.parse_args(argv)
    spec = OA_PDF_SEEDS[args.slug]
    state = run_ingest_oa_pdf(spec)
    assert state.meta is not None
    print(
        json.dumps(
            {
                "doc_id": state.doc_id,
                "title": state.meta.title,
                "source": state.meta.source.value,
                "source_url": str(state.meta.source_url),
                "pdf_path": str(state.pdf_path),
                "meta_path": str(state.meta_path),
                "receipt_path": str(state.receipt_path),
                "pdf_sha256": state.pdf_sha256,
                "page_count": state.pages,
                "topics": state.meta.topics,
                "needs_human_edit": state.meta.needs_human_edit,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
