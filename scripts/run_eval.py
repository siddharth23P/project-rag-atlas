"""Step 4 eval harness: classic @k (+ optional RAGAS) for one gold doc.

Usage:
  # Draft dry-run (all questions still human_approved=false):
  python -m scripts.run_eval --doc-id arxiv:1706.03762 --allow-draft

  # Metrics gate (approved-only; fails if none approved):
  python -m scripts.run_eval --doc-id arxiv:1706.03762

  # Skip secondary RAGAS judge (also skips answer generation):
  python -m scripts.run_eval --doc-id arxiv:1706.03762 --allow-draft --skip-ragas

RAGAS secondary metrics: context recall/precision, faithfulness, answer
relevancy. Gen metrics generate a grounded answer from retrieved context first.

Requires OPENAI_API_KEY + indexed points for the doc/strategy. Exit 2 when
blocked (missing key / empty doc-scoped index / no approved Qs) — scores
are never faked.
"""

from __future__ import annotations

import argparse
import json
import sys

from dotenv import load_dotenv

load_dotenv()

from rag.eval.harness import DEFAULT_KS, format_metric_table, run_eval


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--doc-id", default="arxiv:1706.03762")
    p.add_argument(
        "--k",
        dest="ks",
        type=int,
        nargs="+",
        default=list(DEFAULT_KS),
        help="k values for Recall/Precision/MRR (default: 3 5 10)",
    )
    p.add_argument(
        "--allow-draft",
        action="store_true",
        help="Include human_approved=false questions (dry-run only; not the metrics gate)",
    )
    p.add_argument(
        "--skip-ragas",
        action="store_true",
        help=(
            "Skip secondary RAGAS (context recall/precision, faithfulness, "
            "answer relevancy) and answer generation"
        ),
    )
    p.add_argument(
        "--chunk-strategy-id",
        default=None,
        help="Override strategy filter (default: gold file chunk_strategy_id)",
    )
    p.add_argument(
        "--no-persist",
        action="store_true",
        help="Do not write data/runs/ artifact",
    )
    p.add_argument(
        "--batch",
        action="store_true",
        default=False,
        help=(
            "Generate grounded answers via OpenAI Batch API (~50%% cheaper, ≤24h). "
            "Also set OPENAI_USE_BATCH=1. Prefer for formal @k; keep sync for smoke."
        ),
    )
    p.add_argument(
        "--retrieve-mode",
        choices=("dense", "hybrid"),
        default=None,
        help=(
            "Retrieval stack: dense (baseline) or hybrid (special-token lexical + RRF "
            "[+ optional rerank]). Default: RETRIEVE_MODE / settings (dense until gates)."
        ),
    )
    p.add_argument(
        "--rerank",
        action="store_true",
        default=False,
        help="Enable local cross-encoder rerank (hybrid only; A2 ablation).",
    )
    p.add_argument(
        "--no-rerank",
        action="store_true",
        default=False,
        help="Force rerank off (overrides RETRIEVE_RERANK).",
    )
    args = p.parse_args(argv)

    rerank: bool | None
    if args.no_rerank:
        rerank = False
    elif args.rerank:
        rerank = True
    else:
        rerank = None

    result = run_eval(
        args.doc_id,
        ks=args.ks,
        allow_draft=args.allow_draft,
        skip_ragas=args.skip_ragas,
        chunk_strategy_id=args.chunk_strategy_id,
        persist=not args.no_persist,
        use_batch=True if args.batch else None,
        retrieve_mode=args.retrieve_mode,
        retrieve_rerank=rerank,
    )

    print(format_metric_table(result))
    summary = {
        "run_id": result.run_id,
        "blocked": result.blocked,
        "n_questions_used": result.n_questions_used,
        "skipped_unapproved": result.skipped_unapproved,
        "collection_points": result.collection_points,
        "retrieve_mode": result.retrieve_mode,
        "retrieve_rerank": result.retrieve_rerank,
        "gate": result.gate,
        "aggregate_atk": result.aggregate_atk,
        "ragas": result.ragas,
        "artifact_path": str(result.artifact_path) if result.artifact_path else None,
        "allow_draft": result.allow_draft,
    }
    print(json.dumps(summary, indent=2))

    if result.blocked:
        print(f"\nBLOCKED: {result.blocked}", file=sys.stderr)
        return 2
    if result.gate and not result.gate.get("pass"):
        print("\nGATE FAIL: per-doc R@3≥0.80 and R@5≥0.95 not met", file=sys.stderr)
        return 3
    print("Eval OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
