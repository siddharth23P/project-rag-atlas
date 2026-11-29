"""Run E1–E5 small-set retrieval eval vs A2 baseline (--skip-ragas).

Fixed small set: weak 11 + 5 A2 near-misses (R@5≈0.90–0.93).

Usage:
  python -m scripts.run_smallset_upgrade_eval --experiment e1k30
  python -m scripts.run_smallset_upgrade_eval --experiment e1k50
  python -m scripts.run_smallset_upgrade_eval --experiment e2
  python -m scripts.run_smallset_upgrade_eval --list-docs
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from rag.config import get_settings
from rag.eval.harness import run_eval

# Weak 11 from hybrid-retrieval-ablation.md
WEAK_11 = [
    "arxiv:2211.09110",  # HELM
    "arxiv:2302.04761",  # Toolformer
    "arxiv:2302.12173",
    "arxiv:2304.03442",  # GenAgents
    "arxiv:2305.18290",  # DPO
    "arxiv:2306.00978",  # AWQ
    "arxiv:2306.05685",  # LLM-as-judge
    "arxiv:2307.02483",  # Jailbroken (A2 pass)
    "arxiv:2309.17453",  # StreamingLLM
    "url:actions-pytest",
    "url:dynamo-sosp07",
]

# A2 near-misses with R@5 in ≈0.90–0.93 (pick 5 closest to gate)
NEAR_MISSES_5 = [
    "arxiv:2310.08560",  # R@5=0.933
    "url:kafka-docs",  # R@5=0.933
    "url:owasp-top-ten",  # R@5=0.933
    "url:vllm-docs",  # R@5=0.933
    "url:fastapi-docs",  # R@5=0.933
]

A2_BASELINE: dict[str, dict[str, float]] = {
    # weak
    "arxiv:2211.09110": {"r3": 0.429, "r5": 0.607},
    "arxiv:2302.04761": {"r3": 0.700, "r5": 0.833},
    "arxiv:2302.12173": {"r3": 0.567, "r5": 0.700},
    "arxiv:2304.03442": {"r3": 0.700, "r5": 0.767},
    "arxiv:2305.18290": {"r3": 0.833, "r5": 0.833},
    "arxiv:2306.00978": {"r3": 0.464, "r5": 0.607},
    "arxiv:2306.05685": {"r3": 0.750, "r5": 0.792},
    "arxiv:2307.02483": {"r3": 0.800, "r5": 0.967},
    "arxiv:2309.17453": {"r3": 0.533, "r5": 0.633},
    "url:actions-pytest": {"r3": 0.667, "r5": 0.667},
    "url:dynamo-sosp07": {"r3": 0.458, "r5": 0.667},
    # near
    "arxiv:2310.08560": {"r3": 0.933, "r5": 0.933},
    "url:kafka-docs": {"r3": 0.933, "r5": 0.933},
    "url:owasp-top-ten": {"r3": 0.933, "r5": 0.933},
    "url:vllm-docs": {"r3": 0.933, "r5": 0.933},
    "url:fastapi-docs": {"r3": 0.867, "r5": 0.933},
}

EXPERIMENTS: dict[str, dict[str, str]] = {
    # E1: stronger CE + K ablation (C1 hybrid + rerank)
    "e1k30": {
        "RETRIEVE_MODE": "hybrid",
        "RETRIEVE_RERANK": "1",
        "RETRIEVE_RERANK_MODEL": "BAAI/bge-reranker-v2-m3",
        "RETRIEVE_K_DENSE": "30",
        "RETRIEVE_K_LEX": "30",
        "RETRIEVE_SPARSE": "0",
        "RETRIEVE_C1_LEX": "1",
        "RETRIEVE_QUERY_REWRITE": "0",
        "RETRIEVE_CE_CHUNK_CONTEXT": "0",
    },
    "e1k50": {
        "RETRIEVE_MODE": "hybrid",
        "RETRIEVE_RERANK": "1",
        "RETRIEVE_RERANK_MODEL": "BAAI/bge-reranker-v2-m3",
        "RETRIEVE_K_DENSE": "50",
        "RETRIEVE_K_LEX": "50",
        "RETRIEVE_SPARSE": "0",
        "RETRIEVE_C1_LEX": "1",
        "RETRIEVE_QUERY_REWRITE": "0",
        "RETRIEVE_CE_CHUNK_CONTEXT": "0",
    },
    # E2: C2 sparse (+ best CE). Keep C1 off to isolate C2; CE from E1.
    "e2": {
        "RETRIEVE_MODE": "hybrid",
        "RETRIEVE_RERANK": "1",
        "RETRIEVE_RERANK_MODEL": "BAAI/bge-reranker-v2-m3",
        "RETRIEVE_K_DENSE": "50",
        "RETRIEVE_K_LEX": "50",
        "RETRIEVE_SPARSE": "1",
        "RETRIEVE_C1_LEX": "0",
        "RETRIEVE_QUERY_REWRITE": "0",
        "RETRIEVE_CE_CHUNK_CONTEXT": "0",
    },
    "e2both": {
        "RETRIEVE_MODE": "hybrid",
        "RETRIEVE_RERANK": "1",
        "RETRIEVE_RERANK_MODEL": "BAAI/bge-reranker-v2-m3",
        "RETRIEVE_K_DENSE": "50",
        "RETRIEVE_K_LEX": "50",
        "RETRIEVE_SPARSE": "1",
        "RETRIEVE_C1_LEX": "1",
        "RETRIEVE_QUERY_REWRITE": "0",
        "RETRIEVE_CE_CHUNK_CONTEXT": "0",
    },
    # E3: multi-query rewrite into best E1/E2 stack
    "e3": {
        "RETRIEVE_MODE": "hybrid",
        "RETRIEVE_RERANK": "1",
        "RETRIEVE_RERANK_MODEL": "BAAI/bge-reranker-v2-m3",
        "RETRIEVE_K_DENSE": "50",
        "RETRIEVE_K_LEX": "50",
        "RETRIEVE_SPARSE": "1",
        "RETRIEVE_C1_LEX": "1",
        "RETRIEVE_QUERY_REWRITE": "1",
        "RETRIEVE_QUERY_REWRITE_N": "2",
        "RETRIEVE_CE_CHUNK_CONTEXT": "0",
    },
    # E4: CE sees chunk_context payload
    "e4": {
        "RETRIEVE_MODE": "hybrid",
        "RETRIEVE_RERANK": "1",
        "RETRIEVE_RERANK_MODEL": "BAAI/bge-reranker-v2-m3",
        "RETRIEVE_K_DENSE": "50",
        "RETRIEVE_K_LEX": "50",
        "RETRIEVE_SPARSE": "1",
        "RETRIEVE_C1_LEX": "1",
        "RETRIEVE_QUERY_REWRITE": "1",
        "RETRIEVE_QUERY_REWRITE_N": "2",
        "RETRIEVE_CE_CHUNK_CONTEXT": "1",
    },
    # E5: after selective contextual re-embed (same retrieve flags as e4)
    "e5": {
        "RETRIEVE_MODE": "hybrid",
        "RETRIEVE_RERANK": "1",
        "RETRIEVE_RERANK_MODEL": "BAAI/bge-reranker-v2-m3",
        "RETRIEVE_K_DENSE": "50",
        "RETRIEVE_K_LEX": "50",
        "RETRIEVE_SPARSE": "1",
        "RETRIEVE_C1_LEX": "1",
        "RETRIEVE_QUERY_REWRITE": "1",
        "RETRIEVE_QUERY_REWRITE_N": "2",
        "RETRIEVE_CE_CHUNK_CONTEXT": "1",
    },
}


def _apply_env(overrides: dict[str, str]) -> None:
    for k, v in overrides.items():
        os.environ[k] = v
    get_settings.cache_clear()


def _passes(r3: float, r5: float) -> bool:
    return r3 >= 0.80 and r5 >= 0.95


def _cohort_docs(cohort: str) -> list[str]:
    if cohort == "weak":
        return list(WEAK_11)
    if cohort == "near":
        return list(NEAR_MISSES_5)
    if cohort == "stubborn":
        return ["arxiv:2211.09110", "arxiv:2309.17453", "url:dynamo-sosp07"]
    return list(WEAK_11) + list(NEAR_MISSES_5)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--experiment",
        choices=sorted(EXPERIMENTS.keys()),
        required=False,
        default=None,
    )
    p.add_argument(
        "--cohort",
        choices=("all", "weak", "near", "stubborn"),
        default="all",
    )
    p.add_argument("--doc-id", action="append", default=None)
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="JSONL output path (default: data/runs/smallset_<exp>.jsonl)",
    )
    p.add_argument("--list-docs", action="store_true")
    p.add_argument("--list-experiments", action="store_true")
    args = p.parse_args(argv)

    if args.list_docs:
        for d in _cohort_docs(args.cohort if args.cohort != "all" else "all"):
            print(d)
        return 0
    if args.list_experiments:
        for name, cfg in EXPERIMENTS.items():
            print(name, json.dumps(cfg))
        return 0
    if not args.experiment:
        print("--experiment required", file=sys.stderr)
        return 2

    docs = args.doc_id or _cohort_docs(args.cohort)
    cfg = EXPERIMENTS[args.experiment]
    _apply_env(cfg)

    out_path = args.out or Path(f"data/runs/smallset_{args.experiment}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    with out_path.open("w", encoding="utf-8") as fh:
        for doc_id in docs:
            print(f"=== {args.experiment} {doc_id} ===", flush=True)
            result = run_eval(
                doc_id,
                ks=[3, 5],
                allow_draft=False,
                skip_ragas=True,
                persist=True,
                retrieve_mode="hybrid",
                retrieve_rerank=True,
            )
            agg = result.aggregate_atk or {}
            r3 = float((agg.get("k3") or {}).get("recall_at_k") or 0.0)
            r5 = float((agg.get("k5") or {}).get("recall_at_k") or 0.0)
            ndcg5 = (agg.get("k5") or {}).get("ndcg_at_k")
            mrr5 = (agg.get("k5") or {}).get("mrr")
            p5 = (agg.get("k5") or {}).get("precision_at_k")
            base = A2_BASELINE.get(doc_id, {})
            row = {
                "experiment": args.experiment,
                "doc_id": doc_id,
                "blocked": result.blocked,
                "n_questions_used": result.n_questions_used,
                "r3": r3,
                "r5": r5,
                "ndcg5": ndcg5,
                "mrr5": mrr5,
                "p5": p5,
                "pass": _passes(r3, r5) if not result.blocked else False,
                "a2_r3": base.get("r3"),
                "a2_r5": base.get("r5"),
                "a2_pass": _passes(base["r3"], base["r5"]) if base else None,
                "delta_r3": (r3 - base["r3"]) if base else None,
                "delta_r5": (r5 - base["r5"]) if base else None,
                "gate": result.gate,
                "run_id": result.run_id,
                "env": cfg,
            }
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)

    n_pass = sum(1 for r in rows if r.get("pass"))
    n_a2 = sum(1 for r in rows if r.get("a2_pass"))
    mean_r3 = sum(r["r3"] for r in rows) / max(1, len(rows))
    mean_r5 = sum(r["r5"] for r in rows) / max(1, len(rows))
    summary = {
        "experiment": args.experiment,
        "n_docs": len(rows),
        "docs_over_floor": n_pass,
        "a2_docs_over_floor": n_a2,
        "mean_r3": round(mean_r3, 4),
        "mean_r5": round(mean_r5, 4),
        "out": str(out_path),
    }
    print(json.dumps(summary, indent=2))
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
