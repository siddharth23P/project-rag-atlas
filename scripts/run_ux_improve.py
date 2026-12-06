#!/usr/bin/env python3
"""Run one ATLAS UX self-improvement cycle (Decisions-gated; never merges).

Examples::

    # Dry-run with seeded demo metrics (no OpenAI)
    python -m scripts.run_ux_improve --dry-run --seed --force --skip-pr

    # Full cycle (needs OPENAI_API_KEY)
    python -m scripts.run_ux_improve --force

    # Weekly cadence entry (GitHub Actions / local cron)
    python -m scripts.run_ux_improve --weekly

    # Aggregate only
    python -m scripts.run_ux_improve --aggregate-only
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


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
    p.add_argument(
        "--weekly",
        action="store_true",
        help=(
            "Weekly scheduler entry: one full Decisions cycle; treat rejected "
            "gate as a completed cycle (exit 0); write a run receipt. Does not "
            "force unless --force is also passed. Never merges."
        ),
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
    for key in ("health_detail", "attribution", "lever", "proposal"):
        block = result.get(key)
        if isinstance(block, dict):
            block.pop("raw_answers", None)

    if args.weekly:
        receipt = _write_weekly_receipt(result, dry_run=args.dry_run, force=args.force)
        result = {**result, "weekly": True, "receipt_path": str(receipt)}

    print(json.dumps(result, indent=2, default=str))
    status = str(result.get("status") or "")
    # Weekly cron: rejected/healthy_noop/wait are valid completed cycles.
    if args.weekly:
        return 0 if status != "incomplete" else 2
    if status in {"rejected", "incomplete"}:
        return 2
    return 0


def _write_weekly_receipt(
    result: dict,
    *,
    dry_run: bool,
    force: bool,
) -> Path:
    from backend import ux_metrics

    runs = ux_metrics.metrics_dir() / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = runs / f"weekly_{stamp}.json"
    payload = {
        "kind": "weekly_ux_improve",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "cadence": "weekly",
        "dry_run": dry_run,
        "force": force,
        "status": result.get("status"),
        "healthy": result.get("healthy"),
        "model": result.get("model"),
        "pr_gate_approved": (result.get("pr_gate") or {}).get("approved"),
        "decision_record_path": (result.get("pr_gate") or {}).get("decision_record_path"),
        "silent_merge_forbidden": True,
        "note": "Scheduled weekly run — Decisions-only; never auto-merges.",
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    sys.exit(main())
