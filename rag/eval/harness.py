"""Eval harness: retrieve gold questions → classic @k (+ optional RAGAS) → persist.

Primary gate: Recall@k / Precision@k / MRR on chunk_id (or page-mapped) anchors.
Secondary: RAGAS context recall / precision + faithfulness / answer relevancy
(needs OpenAI judge; gen metrics need a grounded answer from retrieved context).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag.config import get_settings
from rag.config.paths import doc_id_to_slug, ensure_data_dirs, runs_dir_for
from rag.eval.generate import generate_answers_batch, prepare_generation_contexts
from rag.eval.loader import filter_eval_cases, load_eval_set_for_doc
from rag.eval.metrics_atk import AtKScores, mean_ignore_none, score_atk
from rag.eval.ragas_secondary import RagasRunResult, run_ragas_metrics
from rag.ingest.embed import MissingOpenAIKeyError, require_openai_api_key
from rag.models.eval_case import EvalCase, EvalSet
from rag.observability.langfuse_tracing import traced_span
from rag.retrieve.qdrant_ops import collection_point_count, get_qdrant_client
from rag.retrieve.search import retrieve

DEFAULT_KS = (3, 5, 10)


@dataclass
class QuestionEvalRow:
    question_id: str
    question: str
    question_type: str
    difficulty: str
    human_approved: bool
    relevant_chunk_ids: list[str]
    retrieved_chunk_ids: list[str]
    retrieved_scores: list[float]
    retrieved_contexts: list[str]
    atk: dict[str, dict[str, float | int | None]]
    generated_answer: str | None = None
    ragas_context_recall: float | None = None
    ragas_context_precision: float | None = None
    ragas_faithfulness: float | None = None
    ragas_answer_relevancy: float | None = None
    ragas_error: str | None = None
    generate_error: str | None = None


@dataclass
class EvalRunResult:
    doc_id: str
    chunk_strategy_id: str
    embed_model: str
    judge_model: str
    ks: list[int]
    allow_draft: bool
    n_questions_total: int
    n_questions_used: int
    skipped_unapproved: int
    collection_points: int
    blocked: str | None = None
    aggregate_atk: dict[str, dict[str, float | None]] = field(default_factory=dict)
    ragas: dict[str, Any] = field(default_factory=dict)
    per_question: list[QuestionEvalRow] = field(default_factory=list)
    artifact_path: Path | None = None
    run_id: str = ""
    created_at: str = ""
    retrieve_mode: str = "dense"
    retrieve_rerank: bool = False
    gate: dict[str, Any] = field(default_factory=dict)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _run_id(doc_id: str, strategy_id: str) -> str:
    ts = _utc_now().strftime("%Y%m%dT%H%M%SZ")
    slug = doc_id_to_slug(doc_id)
    safe_strategy = strategy_id.replace("/", "_")
    return f"{ts}_{slug}_{safe_strategy}"


def _atk_dict(scores: AtKScores) -> dict[str, float | int | None]:
    return {
        "recall_at_k": scores.recall_at_k,
        "precision_at_k": scores.precision_at_k,
        "mrr": scores.mrr,
        "ndcg_at_k": scores.ndcg_at_k,
        "hits": scores.hits,
        "k": scores.k,
        "n_relevant": scores.n_relevant,
    }


# Product retrieval floors (locked 2026-11-29) — classic @k only.
GATE_R_AT_3 = 0.80
GATE_R_AT_5 = 0.95


def gate_pass(aggregate_atk: dict[str, dict[str, float | None]]) -> dict[str, Any]:
    """Per-doc floor check: R@3 ≥ 0.80 and R@5 ≥ 0.95."""
    r3 = (aggregate_atk.get("k3") or {}).get("recall_at_k")
    r5 = (aggregate_atk.get("k5") or {}).get("recall_at_k")
    ok3 = r3 is not None and float(r3) >= GATE_R_AT_3
    ok5 = r5 is not None and float(r5) >= GATE_R_AT_5
    return {
        "r_at_3": r3,
        "r_at_5": r5,
        "floor_r_at_3": GATE_R_AT_3,
        "floor_r_at_5": GATE_R_AT_5,
        "pass_r_at_3": ok3,
        "pass_r_at_5": ok5,
        "pass": ok3 and ok5,
    }


def _relevant_ids_for_case(case: EvalCase) -> list[str]:
    """Prefer flattened relevant_chunk_ids; fall back to anchor chunk_ids."""
    if case.relevant_chunk_ids:
        return list(case.relevant_chunk_ids)
    seen: list[str] = []
    for anchor in case.relevant_anchors:
        for cid in anchor.chunk_ids:
            if cid not in seen:
                seen.append(cid)
    return seen


def _persist_run(result: EvalRunResult) -> Path:
    ensure_data_dirs()
    out_dir = runs_dir_for(result.doc_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result.run_id}.json"
    payload = {
        "run_id": result.run_id,
        "created_at": result.created_at,
        "doc_id": result.doc_id,
        "chunk_strategy_id": result.chunk_strategy_id,
        "embed_model": result.embed_model,
        "judge_model": result.judge_model,
        "ks": result.ks,
        "allow_draft": result.allow_draft,
        "n_questions_total": result.n_questions_total,
        "n_questions_used": result.n_questions_used,
        "skipped_unapproved": result.skipped_unapproved,
        "collection_points": result.collection_points,
        "blocked": result.blocked,
        "retrieve_mode": result.retrieve_mode,
        "retrieve_rerank": result.retrieve_rerank,
        "gate": result.gate,
        "aggregate_atk": result.aggregate_atk,
        "ragas": result.ragas,
        "per_question": [asdict(q) for q in result.per_question],
        "primary_gate": "classic_atk_retrieval_only",
        "secondary": (
            "ragas_context_recall_precision_faithfulness_answer_relevancy"
        ),
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def format_metric_table(result: EvalRunResult) -> str:
    """Human-readable aggregate table for stdout / status reports."""

    def fmt(v: float | None) -> str:
        return "—" if v is None else f"{v:.3f}"

    lines = [
        f"doc_id={result.doc_id}  strategy={result.chunk_strategy_id}  "
        f"embed={result.embed_model}  n={result.n_questions_used}  "
        f"mode={result.retrieve_mode}"
        + ("+rerank" if result.retrieve_rerank else "")
        + ("  [DRAFT]" if result.allow_draft else ""),
        "",
        f"{'k':>4}  {'Recall@k':>10}  {'Precision@k':>12}  {'MRR@k':>8}  {'NDCG@k':>8}",
        "-" * 50,
    ]
    for k in result.ks:
        agg = result.aggregate_atk.get(f"k{k}", {})
        lines.append(
            f"{k:>4}  {fmt(agg.get('recall_at_k')):>10}  "
            f"{fmt(agg.get('precision_at_k')):>12}  {fmt(agg.get('mrr')):>8}  "
            f"{fmt(agg.get('ndcg_at_k')):>8}"
        )
    if result.gate:
        passed = result.gate.get("pass")
        lines.append("")
        lines.append(
            f"Gate R@3≥{GATE_R_AT_3:.2f} R@5≥{GATE_R_AT_5:.2f}: "
            f"{'PASS' if passed else 'FAIL'}  "
            f"(R@3={fmt(result.gate.get('r_at_3'))}  "
            f"R@5={fmt(result.gate.get('r_at_5'))})"
        )

    ragas = result.ragas or {}
    if ragas.get("enabled") and not ragas.get("blocked"):
        lines.append("")
        n_err = ragas.get("n_errors", 0)
        err_bit = f"  n_errors={n_err}" if n_err else ""
        lines.append(
            "RAGAS (secondary): "
            f"context_recall={_fmt_opt(ragas.get('mean_context_recall'))}  "
            f"context_precision={_fmt_opt(ragas.get('mean_context_precision'))}  "
            f"faithfulness={_fmt_opt(ragas.get('mean_faithfulness'))}  "
            f"answer_relevancy={_fmt_opt(ragas.get('mean_answer_relevancy'))}  "
            f"n_scored={ragas.get('n_scored')}{err_bit}  "
            f"judge={ragas.get('judge_model')}"
        )
    elif ragas.get("blocked"):
        lines.append("")
        lines.append(f"RAGAS: blocked — {ragas.get('blocked')}")
    return "\n".join(lines)


def _fmt_opt(v: Any) -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):.3f}"
    except (TypeError, ValueError):
        return str(v)


def run_eval(
    doc_id: str,
    *,
    ks: list[int] | tuple[int, ...] = DEFAULT_KS,
    allow_draft: bool = False,
    skip_ragas: bool = False,
    chunk_strategy_id: str | None = None,
    persist: bool = True,
    gold_chunk_ids_by_question: dict[str, list[str]] | None = None,
    use_batch: bool | None = None,
    retrieve_mode: str | None = None,
    retrieve_rerank: bool | None = None,
) -> EvalRunResult:
    """Run retrieval eval for one doc. Exits early with blocked note if no OpenAI key.

    ``gold_chunk_ids_by_question`` overrides per-question gold ids (used by Step 5
    ablation after quote→chunk remapping).

    ``use_batch=True`` (or ``OPENAI_USE_BATCH=1``) routes bulk answer generation
    through the OpenAI Batch API when enough questions are present.

    ``retrieve_mode`` / ``retrieve_rerank`` override settings for A0–A2 ablations
    (product gate is retrieval-only; prefer ``skip_ragas=True``).
    """
    settings = get_settings()
    eval_set: EvalSet = load_eval_set_for_doc(doc_id)
    strategy_id = chunk_strategy_id or eval_set.chunk_strategy_id
    ks_list = sorted({int(k) for k in ks if int(k) > 0})
    if not ks_list:
        ks_list = list(DEFAULT_KS)
    max_k = max(ks_list)
    mode = (retrieve_mode if retrieve_mode is not None else settings.retrieve_mode).strip().lower()
    if mode not in {"dense", "hybrid"}:
        mode = "dense"
    do_rerank = (
        bool(retrieve_rerank)
        if retrieve_rerank is not None
        else bool(settings.retrieve_rerank)
    )
    if mode == "dense":
        do_rerank = False

    created = _utc_now()
    run_id = _run_id(doc_id, strategy_id)
    cases = filter_eval_cases(eval_set, allow_draft=allow_draft)
    skipped = len(eval_set.questions) - len(cases)

    result = EvalRunResult(
        doc_id=doc_id,
        chunk_strategy_id=strategy_id,
        embed_model=settings.openai_embedding_model,
        judge_model=settings.openai_chat_model,
        ks=ks_list,
        allow_draft=allow_draft,
        n_questions_total=len(eval_set.questions),
        n_questions_used=len(cases),
        skipped_unapproved=skipped,
        collection_points=0,
        run_id=run_id,
        created_at=created.isoformat(),
        retrieve_mode=mode,
        retrieve_rerank=do_rerank,
    )

    tags = [
        f"doc_id:{doc_id}",
        f"chunk_strategy_id:{strategy_id}",
        f"embed_model:{settings.openai_embedding_model}",
        "step4",
        "eval",
    ]
    meta = {
        "run_type": "eval",
        "doc_id": doc_id,
        "chunk_strategy_id": strategy_id,
        "embed_model": settings.openai_embedding_model,
        "judge_model": settings.openai_chat_model,
        "allow_draft": allow_draft,
        "ks": ks_list,
        "run_id": run_id,
        "retrieve_mode": mode,
        "retrieve_rerank": do_rerank,
    }

    with traced_span(
        "eval.load_gold",
        trace_name="step4-eval",
        metadata=meta,
        tags=tags,
        input={"doc_id": doc_id, "allow_draft": allow_draft},
    ) as span:
        span.update(
            output={
                "n_total": result.n_questions_total,
                "n_used": result.n_questions_used,
                "skipped_unapproved": skipped,
            }
        )

    if not cases:
        result.blocked = (
            "No approved questions — set human_approved=true or pass --allow-draft "
            "for a dry run on drafts"
        )
        if persist:
            result.artifact_path = _persist_run(result)
        return result

    # Key gate — no fake scores
    try:
        api_key = require_openai_api_key()
    except MissingOpenAIKeyError as exc:
        result.blocked = str(exc)
        if persist:
            result.artifact_path = _persist_run(result)
        return result

    try:
        client = get_qdrant_client()
        # Scope readiness to this doc + strategy so a non-empty collection that
        # lacks this paper cannot look like a successful eval.
        result.collection_points = collection_point_count(
            client,
            doc_id=doc_id,
            chunk_strategy_id=strategy_id,
        )
    except Exception as exc:  # noqa: BLE001
        result.blocked = f"Qdrant unreachable: {exc}"
        if persist:
            result.artifact_path = _persist_run(result)
        return result

    if result.collection_points == 0:
        result.blocked = (
            f"No indexed points for doc_id={doc_id!r} strategy={strategy_id!r} — "
            "index the doc first (python -m scripts.index_doc --doc-id …)"
        )
        if persist:
            result.artifact_path = _persist_run(result)
        return result

    # Refuse empty gold ids (undefined @k) — integrity Step 3 should catch this first.
    empty_gold = [c.question_id for c in cases if not _relevant_ids_for_case(c)]
    if empty_gold:
        result.blocked = (
            f"Empty gold chunk ids for questions: {', '.join(empty_gold)} "
            "(undefined @k; run validate_eval integrity)"
        )
        if persist:
            result.artifact_path = _persist_run(result)
        return result

    rows: list[QuestionEvalRow] = []
    with traced_span(
        "metrics.classic_atk",
        trace_name="step4-eval-atk",
        metadata=meta,
        tags=tags,
        input={"n": len(cases), "ks": ks_list},
    ) as span:
        for case in cases:
            if gold_chunk_ids_by_question is not None:
                gold_ids = list(gold_chunk_ids_by_question.get(case.question_id, []))
            else:
                gold_ids = _relevant_ids_for_case(case)
            try:
                hits = retrieve(
                    case.question,
                    k=max_k,
                    doc_id=doc_id,
                    chunk_strategy_id=strategy_id,
                    mode=mode,
                    rerank=do_rerank,
                )
            except MissingOpenAIKeyError as exc:
                result.blocked = str(exc)
                break

            retrieved_ids = [str(h.get("chunk_id") or "") for h in hits]
            retrieved_scores = [float(h.get("score") or 0.0) for h in hits]
            contexts: list[str] = []
            for h in hits:
                text = (h.get("payload") or {}).get("text") or h.get("text_preview") or ""
                contexts.append(str(text))

            atk_map: dict[str, dict[str, float | int | None]] = {}
            for k in ks_list:
                atk_map[f"k{k}"] = _atk_dict(score_atk(gold_ids, retrieved_ids, k=k))

            rows.append(
                QuestionEvalRow(
                    question_id=case.question_id,
                    question=case.question,
                    question_type=case.question_type.value,
                    difficulty=case.difficulty.value,
                    human_approved=case.human_approved,
                    relevant_chunk_ids=gold_ids,
                    retrieved_chunk_ids=retrieved_ids,
                    retrieved_scores=retrieved_scores,
                    retrieved_contexts=contexts,
                    atk=atk_map,
                )
            )

        result.per_question = rows
        # Aggregate
        agg: dict[str, dict[str, float | None]] = {}
        for k in ks_list:
            key = f"k{k}"
            agg[key] = {
                "recall_at_k": mean_ignore_none(
                    [r.atk[key]["recall_at_k"] for r in rows]  # type: ignore[list-item]
                ),
                "precision_at_k": mean_ignore_none(
                    [r.atk[key]["precision_at_k"] for r in rows]  # type: ignore[list-item]
                ),
                "mrr": mean_ignore_none([r.atk[key]["mrr"] for r in rows]),  # type: ignore[list-item]
                "ndcg_at_k": mean_ignore_none(
                    [r.atk[key]["ndcg_at_k"] for r in rows]  # type: ignore[list-item]
                ),
            }
        result.aggregate_atk = agg
        result.gate = gate_pass(agg) if rows and not result.blocked else {}
        span.update(
            output={
                "n_scored": len(rows),
                "aggregate_atk": agg,
                "gate": result.gate,
                "blocked": result.blocked,
            }
        )

    if result.blocked:
        if persist:
            result.artifact_path = _persist_run(result)
        return result

    # Generate grounded answers (needed for faithfulness / answer relevancy).
    # Prepare contexts once so Faithfulness judges the same truncation as gen.
    # Prefer Batch API for formal @k / Wave E when OPENAI_USE_BATCH=1.
    prepared_contexts: dict[str, list[str]] = {}
    with traced_span(
        "generate.answer",
        trace_name="step4-eval-generate",
        metadata=meta,
        tags=tags,
        input={"n": len(rows), "skip_ragas": skip_ragas, "use_batch": use_batch},
    ) as span:
        if not skip_ragas:
            for row in rows:
                # Same prepare() input for gen + Faithfulness (idempotent on raw).
                prepared_contexts[row.question_id] = prepare_generation_contexts(
                    row.retrieved_contexts
                )
            try:
                answers = generate_answers_batch(
                    [
                        {
                            "custom_id": row.question_id,
                            "question": row.question,
                            "contexts": row.retrieved_contexts,
                        }
                        for row in rows
                    ],
                    api_key=api_key,
                    model=settings.openai_chat_model,
                    use_batch=use_batch,
                )
                for row in rows:
                    row.generated_answer = answers.get(row.question_id, "")
            except Exception as exc:  # noqa: BLE001
                for row in rows:
                    row.generate_error = str(exc)
                    row.generated_answer = ""
        span.update(
            output={
                "n_generated": sum(1 for r in rows if r.generated_answer),
                "n_generate_errors": sum(1 for r in rows if r.generate_error),
            }
        )

    # Secondary RAGAS (context + generation metrics)
    ragas_result: RagasRunResult
    with traced_span(
        "metrics.ragas",
        trace_name="step4-eval-ragas",
        metadata=meta,
        tags=tags,
        input={"skip_ragas": skip_ragas, "n": len(rows)},
    ) as span:
        if skip_ragas:
            ragas_result = RagasRunResult(
                enabled=False,
                blocked="--skip-ragas",
                judge_model=None,
                per_question=[],
            )
        else:
            samples = [
                {
                    "question_id": r.question_id,
                    "user_input": r.question,
                    # Same truncation the chat model saw (not full retrieve list).
                    "retrieved_contexts": prepared_contexts.get(
                        r.question_id, r.retrieved_contexts
                    ),
                    "reference": next(
                        (c.answer_reference for c in cases if c.question_id == r.question_id),
                        "",
                    ),
                    "response": r.generated_answer or "",
                }
                for r in rows
            ]
            ragas_result = run_ragas_metrics(
                samples,
                judge_model=settings.openai_chat_model,
                api_key=api_key,
                embed_model=settings.openai_embedding_model,
                include_generation_metrics=True,
            )
            # Attach per-question
            by_id = {q.question_id: q for q in ragas_result.per_question}
            for row in rows:
                rq = by_id.get(row.question_id)
                if rq:
                    row.ragas_context_recall = rq.context_recall
                    row.ragas_context_precision = rq.context_precision
                    row.ragas_faithfulness = rq.faithfulness
                    row.ragas_answer_relevancy = rq.answer_relevancy
                    row.ragas_error = rq.error

        n_scored = sum(
            1
            for q in ragas_result.per_question
            if q.context_recall is not None
            or q.context_precision is not None
            or q.faithfulness is not None
            or q.answer_relevancy is not None
        )
        n_errors = sum(1 for q in ragas_result.per_question if q.error)
        blocked = ragas_result.blocked
        if (
            ragas_result.enabled
            and not blocked
            and ragas_result.per_question
            and n_scored == 0
        ):
            blocked = (
                f"RAGAS secondary: all {len(ragas_result.per_question)} questions "
                "failed judge scoring (no fake means)"
            )
            ragas_result.blocked = blocked
            ragas_result.mean_context_recall = None
            ragas_result.mean_context_precision = None
            ragas_result.mean_faithfulness = None
            ragas_result.mean_answer_relevancy = None

        result.ragas = {
            "enabled": ragas_result.enabled,
            "blocked": blocked,
            "judge_model": ragas_result.judge_model,
            "mean_context_recall": ragas_result.mean_context_recall,
            "mean_context_precision": ragas_result.mean_context_precision,
            "mean_faithfulness": ragas_result.mean_faithfulness,
            "mean_answer_relevancy": ragas_result.mean_answer_relevancy,
            "n_scored": n_scored,
            "n_errors": n_errors,
            "n_questions": len(ragas_result.per_question),
        }
        span.update(output=result.ragas)

    if persist:
        result.artifact_path = _persist_run(result)
    return result
