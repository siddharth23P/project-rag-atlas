"""Rebuild agentic chunks, lock snapshot, remap approved gold quotes.

Usage:
  python -m scripts.remap_agentic_gold --doc-id arxiv:1706.03762

Requires OPENAI_API_KEY. Does not call Qdrant. Writes:
  - data/eval/locks/<strategy>_<slug>.chunks.json
  - updates data/eval/<slug>.json chunk ids + strategy_id
  - updates data/meta/<slug>.json chunk_strategy_id

If the LLM window omits a gold quote that still exists in the PDF extract,
a verbatim coverage chunk is appended so integrity stays honest (full-quote).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone

from dotenv import load_dotenv

load_dotenv()

from rag.config.paths import eval_path_for, meta_path_for, source_path_for
from rag.eval.integrity import save_locked_chunks, validate_eval_integrity
from rag.eval.loader import load_eval_set_for_doc
from rag.eval.remap_gold import (
    find_chunks_for_quote,
    find_chunks_for_section,
    normalize_for_match,
    remap_diagnostics,
)
from rag.ingest.agentic_chunk import get_fallback_stats
from rag.ingest.chunk import chunk_document, estimate_tokens, rfc3339_date
from rag.ingest.embed import MissingOpenAIKeyError, require_openai_api_key
from rag.ingest.index_pipeline import load_meta, update_meta_chunk_strategy
from rag.ingest.parse import extract_document_text
from rag.models.chunk import Chunk, ChunkConfig, ChunkStrategy
from rag.models.eval_case import EvalSet


def _carve_quote_span(
    text: str,
    quote: str,
    *,
    section: str | None,
    chunk_size: int,
) -> str | None:
    """Return a ≤chunk_size verbatim window from ``text`` containing ``quote``.

    Centers on the quote when a paragraph window + ``[Section: …]`` prefix would
    truncate the matched span. When the quote alone exceeds the remaining
    budget, emits prefix + exact match (may exceed ``chunk_size``; integrity
    only requires the quote ⊂ chunk text).
    """
    words = re.findall(r"\S+", quote)
    if not words:
        return None
    pat = r"\s+".join(re.escape(w) for w in words)
    m = re.search(pat, text)
    if not m:
        m = re.search(r"\s+".join(re.escape(w) for w in words[:8]), text, flags=re.I)
    if not m:
        return None
    start, end = m.start(), m.end()
    match_len = end - start
    prefix = f"[Section: {section}]\n" if section else ""
    budget = max(1, chunk_size - len(prefix))
    if budget < match_len:
        # Quote alone exceeds budget — emit prefix + exact match.
        body = prefix + text[start:end].strip()
        if normalize_for_match(quote) not in normalize_for_match(body):
            return None
        return body

    def _body_from(left: int, right: int) -> str | None:
        span = text[left:right].strip()
        if len(span) > budget:
            # Keep the quote inside the truncated window.
            local = text[left:right]
            rel = local.find(text[start:end])
            if rel < 0:
                rel = 0
            qlen = end - start
            keep_left = max(0, rel - max(0, (budget - qlen) // 2))
            span = local[keep_left : keep_left + budget].strip()
        body = prefix + span
        if normalize_for_match(quote) not in normalize_for_match(body):
            return None
        return body

    left = text.rfind("\n\n", max(0, end - budget), start)
    left = left + 2 if left != -1 else max(0, end - budget)
    right = text.find("\n\n", end, left + budget)
    right = right if right != -1 else min(len(text), left + budget)
    body = _body_from(left, right)
    if body:
        return body
    # Center a raw window on the quote (ignores paragraph boundaries).
    pad = max(0, (budget - match_len) // 2)
    left = max(0, start - pad)
    right = min(len(text), left + budget)
    return _body_from(left, right)


def ensure_gold_quote_coverage(
    chunks: list[Chunk],
    *,
    text: str,
    meta,
    config: ChunkConfig,
    eval_set: EvalSet,
) -> list[Chunk]:
    """Append verbatim coverage chunks for any gold quote missing from ``chunks``."""
    out = list(chunks)
    strategy_id = config.strategy_id()
    for case in eval_set.questions:
        for anchor in case.relevant_anchors:
            quote = (anchor.quote or "").strip()
            if not quote or find_chunks_for_quote(quote, out):
                continue
            body = _carve_quote_span(
                text,
                quote,
                section=anchor.section,
                chunk_size=config.chunk_size,
            )
            if not body:
                raise RuntimeError(
                    f"cannot cover gold quote for {case.question_id}: {quote[:80]!r}"
                )
            ordinal = len(out)
            out.append(
                Chunk(
                    chunk_id=f"{meta.doc_id}::c{ordinal:04d}",
                    doc_id=meta.doc_id,
                    ordinal=ordinal,
                    text=body,
                    section_path=anchor.section,
                    token_estimate=estimate_tokens(body),
                    title=meta.title,
                    topics=list(meta.topics),
                    paper_type=meta.paper_type.value if meta.paper_type else None,
                    published_date=rfc3339_date(meta.published_date),
                    chunk_strategy_id=strategy_id,
                    embed_model="integrity-lock",
                )
            )
            print(
                f"coverage: {case.question_id} -> c{ordinal:04d}",
                flush=True,
            )
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--doc-id", default="arxiv:1706.03762")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    try:
        require_openai_api_key()
    except MissingOpenAIKeyError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2

    doc_id = args.doc_id
    config = ChunkConfig(strategy=ChunkStrategy.agentic, chunk_size=1000, overlap=0)
    strategy_id = config.strategy_id()
    if strategy_id != "agentic_v1_c1000_o0_std":
        print(f"unexpected strategy_id {strategy_id}", file=sys.stderr)
        return 1

    meta = load_meta(doc_id)
    source = source_path_for(doc_id)
    if not source.is_file():
        print(f"ERROR: missing source artifact: {source}", file=sys.stderr)
        return 1
    text = extract_document_text(source)
    print(f"Chunking {doc_id} with {strategy_id} from {source.name} …", flush=True)
    chunks = chunk_document(text, meta, config, embed_model="integrity-lock")
    stats = get_fallback_stats()
    print(
        f"chunks={len(chunks)} llm_ok={stats['llm_ok']} "
        f"llm_fallback={stats['llm_fallback']}",
        flush=True,
    )

    eval_set = load_eval_set_for_doc(doc_id)
    chunks = ensure_gold_quote_coverage(
        chunks, text=text, meta=meta, config=config, eval_set=eval_set
    )
    print(f"chunks_after_coverage={len(chunks)}", flush=True)

    diag = remap_diagnostics(eval_set, chunks)
    for r in diag:
        print(
            f"  {r.question_id}: ids={r.chunk_ids} via={r.matched_via} "
            f"unmatched={len(r.unmatched_quotes)}"
        )
        if any(v != "quote" for v in r.matched_via) or r.unmatched_quotes:
            print(
                f"ERROR: {r.question_id} must remap via full quote only",
                file=sys.stderr,
            )
            return 1

    questions = []
    for case in eval_set.questions:
        data = case.model_dump(mode="json")
        new_anchors = []
        for anchor in case.relevant_anchors:
            ids: list[str] = []
            if anchor.quote:
                # Prefer a single natural hit over natural+coverage duals.
                ids = find_chunks_for_quote(anchor.quote, chunks, minimal=True)
            if not ids and anchor.section:
                ids = find_chunks_for_section(anchor.section, chunks)
            if not ids:
                print(f"ERROR: {case.question_id} anchor failed remap", file=sys.stderr)
                return 1
            ad = anchor.model_dump(mode="json")
            ad["chunk_ids"] = ids
            new_anchors.append(ad)
        flat: list[str] = []
        for a in new_anchors:
            for cid in a["chunk_ids"]:
                if cid not in flat:
                    flat.append(cid)
        data["relevant_anchors"] = new_anchors
        data["relevant_chunk_ids"] = flat
        questions.append(data)

    notes = (
        f"PDF-verified quotes remapped onto locked {strategy_id} "
        f"({datetime.now(timezone.utc).strftime('%Y-%m-%d')}). "
        "Integrity uses data/eval/locks snapshot (full-quote match). "
        "Coverage chunks appended when agentic windows omitted a gold span."
    )
    updated = EvalSet.model_validate(
        {
            "schema_version": eval_set.schema_version,
            "doc_id": eval_set.doc_id,
            "title": eval_set.title,
            "chunk_strategy_id": strategy_id,
            "human_approved": True,
            "notes": notes,
            "questions": questions,
        }
    )

    report = validate_eval_integrity(updated, chunks=chunks)
    print(f"integrity_pre_write: ok={report.ok} n_chunks={report.n_chunks}")
    for issue in report.issues:
        print(f"  {issue.level} {issue.code} [{issue.question_id}]: {issue.message}")
    if not report.ok:
        print("Integrity FAILED against remapped agentic chunks", file=sys.stderr)
        return 1

    if args.dry_run:
        print("dry-run: not writing")
        return 0

    lock_path = save_locked_chunks(doc_id, strategy_id, chunks)
    eval_path = eval_path_for(doc_id)
    eval_path.write_text(
        json.dumps(updated.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    update_meta_chunk_strategy(meta, strategy_id)
    print(f"wrote lock={lock_path}")
    print(f"wrote eval={eval_path}")
    print(f"wrote meta={meta_path_for(doc_id)}")

    reloaded = load_eval_set_for_doc(doc_id)
    report2 = validate_eval_integrity(reloaded)
    print(f"integrity_post_write: ok={report2.ok} n_chunks={report2.n_chunks}")
    for issue in report2.issues:
        print(f"  {issue.level} {issue.code} [{issue.question_id}]: {issue.message}")
    if not report2.ok:
        return 1
    print("Remap + lock OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
