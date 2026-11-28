"""Step 5 chunk ablation: index several strategies, remap gold quotes, compare @k.

Same embed model + gold set; only ChunkConfig changes. Classic Recall/Precision@k
+ MRR are the primary gate; RAGAS is skipped by default (secondary).

Usage:
  python -m scripts.run_chunk_ablation --doc-id arxiv:1706.03762 --allow-draft

  # Custom strategies (JSON list of ChunkConfig fields):
  python -m scripts.run_chunk_ablation --strategies-json strategies.json

Requires OPENAI_API_KEY + Qdrant. Scores are never faked (exit 2 if blocked).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from rag.config.paths import RUNS_DIR, doc_id_to_slug, ensure_data_dirs
from rag.eval.harness import DEFAULT_KS, run_eval
from rag.eval.loader import filter_eval_cases, load_eval_set_for_doc
from rag.eval.remap_gold import remap_diagnostics, remap_eval_set
from rag.ingest.embed import MissingOpenAIKeyError, require_openai_api_key
from rag.ingest.index_pipeline import run_index
from rag.models.chunk import ChunkConfig, ChunkStrategy

# Expanded ablation grid (Phase 1 — no semantic/late-chunk embedding splits).
# Sources informing the grid: LangChain recursive default; ACL'25 Findings
# (semantic chunking not consistently worth the cost); structure/section
# packing for scientific PDFs; ~10–20% overlap vs 0; smaller ~1k-char packs
# approximating ~256-token literature sweeps.
DEFAULT_STRATEGIES: list[ChunkConfig] = [
    # A — locked candidate / Step 4 baseline
    ChunkConfig(strategy=ChunkStrategy.recursive, chunk_size=2800, overlap=350),
    # B — section-aware (heading lever), same size/overlap
    ChunkConfig(strategy=ChunkStrategy.section_aware, chunk_size=2800, overlap=350),
    # C — recursive mid size
    ChunkConfig(strategy=ChunkStrategy.recursive, chunk_size=1600, overlap=200),
    # D — fixed window sanity check (same size/overlap as A)
    ChunkConfig(strategy=ChunkStrategy.fixed, chunk_size=2800, overlap=350),
    # E — smaller recursive (~literature 256-token region in chars)
    ChunkConfig(strategy=ChunkStrategy.recursive, chunk_size=1000, overlap=150),
    # F — overlap lever: same size as A, zero overlap
    ChunkConfig(strategy=ChunkStrategy.recursive, chunk_size=2800, overlap=0),
    # G — paragraph packing (blank-line merge; no sliding overlap)
    ChunkConfig(strategy=ChunkStrategy.paragraph, chunk_size=2800, overlap=0),
    # H — section-aware + smaller + no overlap (structure-first PDF advice)
    ChunkConfig(strategy=ChunkStrategy.section_aware, chunk_size=1600, overlap=0),
    # I — agentic / LLM smart chunking (section-scoped; uses chat model)
    ChunkConfig(strategy=ChunkStrategy.agentic, chunk_size=1000, overlap=0),
]


def _repo_relative(path: Path | None) -> str | None:
    """Persist paths relative to repo root (never absolute host paths)."""
    if path is None:
        return None
    try:
        from rag.config.paths import REPO_ROOT

        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return path.name


@dataclass
class StrategyAblationRow:
    chunk_strategy_id: str
    strategy: str
    chunk_size: int
    overlap: int
    chunk_count: int
    points_upserted: int
    n_questions: int
    remap_unmatched: int
    aggregate_atk: dict[str, dict[str, float | None]]
    eval_run_id: str | None = None
    artifact_path: str | None = None
    blocked: str | None = None
    llm_ok: int | None = None
    llm_fallback: int | None = None


@dataclass
class AblationSummary:
    doc_id: str
    embed_model: str
    allow_draft: bool
    ks: list[int]
    created_at: str
    recommendation: str
    locked_chunk_strategy_id: str
    rows: list[StrategyAblationRow] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _fmt(v: float | None) -> str:
    return "—" if v is None else f"{v:.3f}"


def _score_tuple(row: StrategyAblationRow, primary_k: int = 5) -> tuple[float, float, float]:
    """Sort key: higher Recall@k, then MRR, then Precision@k."""
    agg = row.aggregate_atk.get(f"k{primary_k}", {})
    return (
        float(agg.get("recall_at_k") or 0.0),
        float(agg.get("mrr") or 0.0),
        float(agg.get("precision_at_k") or 0.0),
    )


def choose_winner(rows: list[StrategyAblationRow], *, primary_k: int = 5) -> StrategyAblationRow:
    ok = [r for r in rows if not r.blocked and r.aggregate_atk]
    if not ok:
        raise RuntimeError("No successful ablation rows to pick a winner from")
    return max(ok, key=lambda r: _score_tuple(r, primary_k))


def format_comparison_table(summary: AblationSummary, *, primary_k: int = 5) -> str:
    lines = [
        f"doc_id={summary.doc_id}  embed={summary.embed_model}  "
        f"allow_draft={summary.allow_draft}  primary_k={primary_k}",
        "",
        f"{'strategy_id':<40} {'n':>4} {'R@5':>6} {'P@5':>6} {'MRR':>6} {'R@3':>6} {'R@10':>6}",
        "-" * 82,
    ]
    for row in summary.rows:
        if row.blocked:
            lines.append(f"{row.chunk_strategy_id:<40} BLOCKED: {row.blocked}")
            continue
        a5 = row.aggregate_atk.get("k5", {})
        a3 = row.aggregate_atk.get("k3", {})
        a10 = row.aggregate_atk.get("k10", {})
        lines.append(
            f"{row.chunk_strategy_id:<40} {row.chunk_count:>4} "
            f"{_fmt(a5.get('recall_at_k')):>6} {_fmt(a5.get('precision_at_k')):>6} "
            f"{_fmt(a5.get('mrr')):>6} {_fmt(a3.get('recall_at_k')):>6} "
            f"{_fmt(a10.get('recall_at_k')):>6}"
        )
    lines.append("")
    lines.append(f"LOCKED default: {summary.locked_chunk_strategy_id}")
    lines.append(summary.recommendation)
    return "\n".join(lines)


def _recommendation_text(winner: StrategyAblationRow, rows: list[StrategyAblationRow]) -> str:
    a5 = winner.aggregate_atk.get("k5", {})
    others = [
        r.chunk_strategy_id
        for r in rows
        if r.chunk_strategy_id != winner.chunk_strategy_id and not r.blocked
    ]
    return (
        f"Lock `{winner.chunk_strategy_id}` as default "
        f"(Recall@5={_fmt(a5.get('recall_at_k'))}, "
        f"Precision@5={_fmt(a5.get('precision_at_k'))}, "
        f"MRR={_fmt(a5.get('mrr'))}"
        f"; compared against {', '.join(others) or 'no peers'}). "
        "Gate uses remapped gold quotes (full-quote match); formal metrics require "
        "human_approved gold + integrity."
    )


def run_ablation(
    doc_id: str,
    *,
    strategies: list[ChunkConfig] | None = None,
    allow_draft: bool = True,
    ks: list[int] | tuple[int, ...] = DEFAULT_KS,
    skip_ragas: bool = True,
    persist: bool = True,
) -> AblationSummary:
    from rag.config import get_settings

    settings = get_settings()
    strategies = strategies or list(DEFAULT_STRATEGIES)
    ks_list = sorted({int(k) for k in ks if int(k) > 0}) or list(DEFAULT_KS)
    created = _utc_now()

    summary = AblationSummary(
        doc_id=doc_id,
        embed_model=settings.openai_embedding_model,
        allow_draft=allow_draft,
        ks=ks_list,
        created_at=created.isoformat(),
        recommendation="",
        locked_chunk_strategy_id="",
    )

    try:
        require_openai_api_key()
    except MissingOpenAIKeyError as exc:
        summary.notes.append(str(exc))
        summary.recommendation = f"BLOCKED: {exc}"
        summary.locked_chunk_strategy_id = ""
        if persist:
            _persist_summary(summary)
        return summary

    eval_set = load_eval_set_for_doc(doc_id)
    cases = filter_eval_cases(eval_set, allow_draft=allow_draft)
    if not cases:
        summary.recommendation = (
            "BLOCKED: no questions — pass --allow-draft or approve gold"
        )
        if persist:
            _persist_summary(summary)
        return summary

    rows: list[StrategyAblationRow] = []
    for config in strategies:
        strategy_id = config.strategy_id()
        print(f"\n=== Ablation: index {strategy_id} ===", flush=True)
        index_result = run_index(doc_id, config=config, replace_doc_points=True)
        if index_result.blocked:
            rows.append(
                StrategyAblationRow(
                    chunk_strategy_id=strategy_id,
                    strategy=config.strategy.value,
                    chunk_size=config.chunk_size,
                    overlap=config.overlap,
                    chunk_count=index_result.chunk_count,
                    points_upserted=0,
                    n_questions=len(cases),
                    remap_unmatched=0,
                    aggregate_atk={},
                    blocked=index_result.blocked,
                )
            )
            continue

        diag = remap_diagnostics(eval_set, index_result.chunks, cases=cases)
        gold_map = remap_eval_set(eval_set, index_result.chunks, cases=cases)
        unmatched = sum(len(d.unmatched_quotes) for d in diag)
        empty_gold = sum(1 for qid, ids in gold_map.items() if not ids)
        if empty_gold:
            summary.notes.append(
                f"{strategy_id}: {empty_gold} questions with empty remapped gold"
            )

        llm_ok = llm_fallback = None
        if config.strategy == ChunkStrategy.agentic:
            from rag.ingest.agentic_chunk import get_fallback_stats

            stats = get_fallback_stats()
            llm_ok = int(stats.get("llm_ok", 0))
            llm_fallback = int(stats.get("llm_fallback", 0))
            summary.notes.append(
                f"{strategy_id}: llm_ok={llm_ok} llm_fallback={llm_fallback}"
            )

        print(
            f"Indexed {index_result.chunk_count} chunks; "
            f"remap unmatched quotes={unmatched}",
            flush=True,
        )
        eval_result = run_eval(
            doc_id,
            ks=ks_list,
            allow_draft=allow_draft,
            skip_ragas=skip_ragas,
            chunk_strategy_id=strategy_id,
            persist=persist,
            gold_chunk_ids_by_question=gold_map,
        )
        rows.append(
            StrategyAblationRow(
                chunk_strategy_id=strategy_id,
                strategy=config.strategy.value,
                chunk_size=config.chunk_size,
                overlap=config.overlap,
                chunk_count=index_result.chunk_count,
                points_upserted=index_result.points_upserted,
                n_questions=eval_result.n_questions_used,
                remap_unmatched=unmatched,
                aggregate_atk=eval_result.aggregate_atk,
                eval_run_id=eval_result.run_id or None,
                artifact_path=_repo_relative(eval_result.artifact_path),
                blocked=eval_result.blocked,
                llm_ok=llm_ok,
                llm_fallback=llm_fallback,
            )
        )

    summary.rows = rows
    ok_rows = [r for r in rows if not r.blocked and r.aggregate_atk]
    if ok_rows:
        winner = choose_winner(ok_rows, primary_k=5)
        summary.locked_chunk_strategy_id = winner.chunk_strategy_id
        summary.recommendation = _recommendation_text(winner, rows)
    else:
        summary.recommendation = "BLOCKED: no successful strategy runs"
        summary.locked_chunk_strategy_id = ""

    if persist:
        path = _persist_summary(summary)
        summary.notes.append(f"summary_path={path}")
    return summary


def _persist_summary(summary: AblationSummary) -> Path:
    ensure_data_dirs()
    out_dir = RUNS_DIR / doc_id_to_slug(summary.doc_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = _utc_now().strftime("%Y%m%dT%H%M%SZ")
    path = out_dir / f"{ts}_chunk_ablation_summary.json"
    payload: dict[str, Any] = {
        "doc_id": summary.doc_id,
        "embed_model": summary.embed_model,
        "allow_draft": summary.allow_draft,
        "ks": summary.ks,
        "created_at": summary.created_at,
        "locked_chunk_strategy_id": summary.locked_chunk_strategy_id,
        "recommendation": summary.recommendation,
        "notes": summary.notes,
        "rows": [asdict(r) for r in summary.rows],
        "primary_gate": "classic_atk_recall@5_then_mrr_then_precision",
        "gold_remapping": "quote_then_section",
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # Stable alias for docs / git (optional tracked exception)
    alias = RUNS_DIR / "chunk_ablation_summary.json"
    alias.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = RUNS_DIR / "chunk_ablation_table.md"
    md.write_text(
        "# Chunk ablation comparison\n\n"
        f"Generated: {summary.created_at}\n\n"
        "```\n"
        + format_comparison_table(summary)
        + "\n```\n",
        encoding="utf-8",
    )
    return path


def _parse_strategies_json(path: Path) -> list[ChunkConfig]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("strategies JSON must be a list of ChunkConfig objects")
    return [ChunkConfig.model_validate(item) for item in raw]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--doc-id", default="arxiv:1706.03762")
    p.add_argument("--allow-draft", action="store_true", default=False)
    p.add_argument(
        "--k",
        dest="ks",
        type=int,
        nargs="+",
        default=list(DEFAULT_KS),
    )
    p.add_argument(
        "--with-ragas",
        action="store_true",
        help="Run secondary RAGAS (default: skip for faster ablation)",
    )
    p.add_argument(
        "--strategies-json",
        type=Path,
        default=None,
        help="Optional JSON list of ChunkConfig dicts (else built-in expanded grid)",
    )
    p.add_argument("--no-persist", action="store_true")
    args = p.parse_args(argv)

    strategies = (
        _parse_strategies_json(args.strategies_json) if args.strategies_json else None
    )
    summary = run_ablation(
        args.doc_id,
        strategies=strategies,
        allow_draft=args.allow_draft,
        ks=args.ks,
        skip_ragas=not args.with_ragas,
        persist=not args.no_persist,
    )
    print()
    print(format_comparison_table(summary))
    print(
        json.dumps(
            {
                "locked_chunk_strategy_id": summary.locked_chunk_strategy_id,
                "recommendation": summary.recommendation,
                "notes": summary.notes,
                "n_strategies": len(summary.rows),
            },
            indent=2,
        )
    )
    if not summary.locked_chunk_strategy_id:
        print(f"\nBLOCKED: {summary.recommendation}", file=sys.stderr)
        return 2
    print("Ablation OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
