"""Validate gold eval JSON against EvalSet schema (Step 3)."""

from __future__ import annotations

import argparse
import sys

from rag.eval.loader import load_eval_set_for_doc
from rag.models.eval_case import QuestionType


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doc-id", default="arxiv:1706.03762")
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
    if eval_set.human_approved:
        print("NOTE: file marked human_approved — ready for Step 4 metrics gate")
    else:
        print("NOTE: draft only — user must approve before metrics gate")

    print("Eval set OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
