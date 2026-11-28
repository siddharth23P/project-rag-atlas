"""Validate gold eval JSON: schema + anti-cheat integrity vs PDF chunks.

Usage:
  python -m scripts.validate_eval --doc-id arxiv:1706.03762
  python -m scripts.validate_eval --doc-id arxiv:1706.03762 --skip-integrity
"""

from __future__ import annotations

import argparse
import sys

from rag.eval.integrity import validate_eval_integrity
from rag.eval.loader import load_eval_set_for_doc
from rag.models.eval_case import QuestionType


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doc-id", default="arxiv:1706.03762")
    parser.add_argument(
        "--skip-integrity",
        action="store_true",
        help="Schema-only (skip PDF rebuild / chunk_id quote checks)",
    )
    args = parser.parse_args(argv)

    eval_set = load_eval_set_for_doc(args.doc_id)
    n = len(eval_set.questions)
    by_type: dict[str, int] = {}
    for q in eval_set.questions:
        by_type[q.question_type.value] = by_type.get(q.question_type.value, 0) + 1

    approved_n = sum(1 for q in eval_set.questions if q.human_approved)
    print(f"doc_id: {eval_set.doc_id}")
    print(f"schema: {eval_set.schema_version}")
    print(f"chunk_strategy_id: {eval_set.chunk_strategy_id}")
    print(f"questions: {n}")
    print(f"by_type: {by_type}")
    print(f"file_human_approved: {eval_set.human_approved}")
    print(f"questions_approved: {approved_n}/{n}")

    if n < 8 or n > 15:
        print(f"WARNING: expected 8–15 questions, got {n}", file=sys.stderr)
    if QuestionType.multi_hop_within_doc.value not in by_type:
        print("WARNING: missing multi_hop_within_doc question", file=sys.stderr)

    if not args.skip_integrity:
        report = validate_eval_integrity(eval_set)
        print(f"integrity_chunks_rebuilt: {report.n_chunks}")
        for issue in report.issues:
            loc = f" [{issue.question_id}]" if issue.question_id else ""
            line = f"{issue.level.upper()} {issue.code}{loc}: {issue.message}"
            print(line, file=sys.stderr if issue.level == "error" else sys.stdout)
        if not report.ok:
            print("Integrity FAILED — gold chunk_ids/quotes inconsistent with PDF index")
            return 1
        print("integrity: OK (chunk_ids ⊂ rebuilt index; quotes ⊂ claimed chunks)")
    else:
        print("integrity: skipped")

    if eval_set.human_approved:
        print("NOTE: file marked human_approved — ready for Step 4 metrics gate")
    else:
        print("NOTE: draft only — approve before metrics gate")

    print("Eval set OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
