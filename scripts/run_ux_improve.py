#!/usr/bin/env python3
"""Run one ATLAS UX self-improvement cycle (Decisions-gated; never merges).

Examples::

    # Dry-run with seeded demo metrics (no OpenAI)
    python -m scripts.run_ux_improve --dry-run --seed --force --skip-pr

    # Full cycle (needs OPENAI_API_KEY)
    python -m scripts.run_ux_improve --force

    # Aggregate only
    python -m scripts.run_ux_improve --aggregate-only
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Use heuristic Decisions stand-in (no OpenAI); still Decisions-shaped",
    )
    p.add_argument(
        "--seed",
        action="store_true",
        help="Seed demo UX events if the store is empty",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Run attribution/proposal even if health looks OK",
    )
    p.add_argument(
        "--skip-pr",
        action="store_true",
        help="Stop after proposal (no PR gate Decisions call)",
    )
    p.add_argument(
        "--no-graph",
        action="store_true",
        help="Use linear pipeline instead of LangGraph",
    )
    p.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Print metric aggregates and exit",
    )
    args = p.parse_args(argv)

    from backend import ux_metrics
    from backend import ux_improve

    if args.seed and not ux_metrics.load_events(limit=1):
        ux_metrics.seed_demo_events()

    if args.aggregate_only:
        agg = ux_metrics.aggregate_metrics()
        path = ux_metrics.save_snapshot(agg)
        print(json.dumps({"snapshot": str(path), "metrics": agg}, indent=2))
        return 0

    result = ux_improve.run_improve_cycle(
        dry_run=args.dry_run,
        force=args.force,
        skip_pr=args.skip_pr,
        use_graph=not args.no_graph and not args.dry_run,
        seed_if_empty=args.seed,
    )
    # Drop bulky raw answer blobs for CLI readability when present.
    for key in ("health_detail", "attribution", "lever"):
        block = result.get(key)
        if isinstance(block, dict):
            block.pop("raw_answers", None)
    print(json.dumps(result, indent=2, default=str))
    status = str(result.get("status") or "")
    if status in {"rejected", "incomplete"}:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
