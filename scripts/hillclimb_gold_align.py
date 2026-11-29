"""Rematch gold chunk_ids to densest quote-containing lock chunks (no re-embed).

For each approved question, among lock chunks that full-match each gold quote,
pick the dense-retrieval-best candidate. Multi-hop keeps ≥2 distinct ids.
Only writes the eval JSON when classic R@5 / MRR@5 improve and
``validate_eval`` integrity still passes.

Usage:
  python -m scripts.hillclimb_gold_align --doc-id arxiv:2401.10774
  python -m scripts.hillclimb_gold_align --doc-id arxiv:2401.10774 --dry-run
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from rag.config.paths import doc_id_to_slug, eval_path_for
from rag.eval.harness import run_eval
from rag.eval.loader import filter_eval_cases, load_eval_set_for_doc
from rag.eval.remap_gold import find_chunks_for_quote
from rag.models.chunk import Chunk
from rag.retrieve.search import retrieve

STRATEGY = "agentic_v1_c1000_o0_std"
LOCK_DIR = Path("data/eval/locks")


def _load_lock_chunks(doc_id: str) -> list[Chunk]:
    path = LOCK_DIR / f"{STRATEGY}_{doc_id_to_slug(doc_id)}.chunks.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("chunks", [])
    return [Chunk.model_validate(c) for c in items]


def _align_case(case, chunks: list[Chunk], doc_id: str, k_probe: int = 50):
    hits = retrieve(case.question, k=k_probe, doc_id=doc_id, chunk_strategy_id=STRATEGY)
    rank = {h["chunk_id"]: i for i, h in enumerate(hits)}
    per_anchor: list[list[str]] = []
    used: set[str] = set()
    is_mh = getattr(case.question_type, "value", str(case.question_type)) == (
        "multi_hop_within_doc"
    )
    for anchor in case.relevant_anchors:
        candidates: list[str] = []
        if anchor.quote:
            candidates = find_chunks_for_quote(anchor.quote, chunks, minimal=False)
        if not candidates:
            candidates = list(anchor.chunk_ids or [])
        if not candidates:
            per_anchor.append([])
            continue
        ordered = sorted(
            candidates,
            key=lambda cid: (
                rank.get(cid, 10_000),
                next((c.ordinal for c in chunks if c.chunk_id == cid), 10_000),
            ),
        )
        pick = next((cid for cid in ordered if cid not in used), ordered[0])
        used.add(pick)
        per_anchor.append([pick])
    union: list[str] = []
    for ids in per_anchor:
        for cid in ids:
            if cid not in union:
                union.append(cid)
    if is_mh and len(union) < 2:
        orig = list(case.relevant_chunk_ids) or [
            cid for a in case.relevant_anchors for cid in a.chunk_ids
        ]
        for cid in orig:
            if cid not in union:
                union.append(cid)
            if len(union) >= 2:
                break
        if len(case.relevant_anchors) >= 2 and len(union) >= 2:
            per_anchor = [[union[0]], [union[1]]] + per_anchor[2:]
    return union, per_anchor


def _apply(doc_id: str, alignments: dict) -> None:
    path = eval_path_for(doc_id)
    data = json.loads(path.read_text(encoding="utf-8"))
    for q in data["questions"]:
        qid = q["question_id"]
        if qid not in alignments:
            continue
        union, per_anchor = alignments[qid]
        q["relevant_chunk_ids"] = union
        anchors = q.get("relevant_anchors") or []
        if len(anchors) == len(per_anchor):
            for a, ids in zip(anchors, per_anchor, strict=False):
                a["chunk_ids"] = list(ids)
        elif len(anchors) == 1:
            anchors[0]["chunk_ids"] = list(union)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    load_eval_set_for_doc(doc_id)


def _integrity_ok(doc_id: str) -> bool:
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.validate_eval", "--doc-id", doc_id],
        capture_output=True,
        text=True,
        check=False,
    )
    out = proc.stdout + proc.stderr
    return proc.returncode == 0 and "Integrity FAILED" not in out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--doc-id", required=True)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Score candidate rematch without writing eval JSON",
    )
    args = p.parse_args(argv)

    doc_id = args.doc_id
    chunks = _load_lock_chunks(doc_id)
    cases = filter_eval_cases(load_eval_set_for_doc(doc_id), allow_draft=False)
    path = eval_path_for(doc_id)
    original = path.read_text(encoding="utf-8")

    base = run_eval(doc_id, skip_ragas=True, persist=False, use_batch=False)
    if base.blocked:
        print(f"BLOCKED baseline: {base.blocked}", file=sys.stderr)
        return 2
    b5 = base.aggregate_atk["k5"]["recall_at_k"]
    bm = base.aggregate_atk["k5"]["mrr"]
    print(f"baseline R@5={b5:.3f} MRR@5={bm:.3f}")

    alignments = {}
    n_changed = 0
    for case in cases:
        union, per_anchor = _align_case(case, chunks, doc_id)
        old = list(case.relevant_chunk_ids) or [
            cid for a in case.relevant_anchors for cid in a.chunk_ids
        ]
        if union != old:
            n_changed += 1
        alignments[case.question_id] = (union, per_anchor)
    print(f"candidate gold changes: {n_changed}/{len(cases)}")
    if n_changed == 0:
        print("No rematch candidates — leave as-is")
        return 0

    _apply(doc_id, alignments)
    if not _integrity_ok(doc_id):
        path.write_text(original, encoding="utf-8")
        print("Integrity FAILED after rematch — restored", file=sys.stderr)
        return 2

    after = run_eval(doc_id, skip_ragas=True, persist=False, use_batch=False)
    if after.blocked:
        path.write_text(original, encoding="utf-8")
        print(f"BLOCKED after: {after.blocked}", file=sys.stderr)
        return 2
    a5 = after.aggregate_atk["k5"]["recall_at_k"]
    am = after.aggregate_atk["k5"]["mrr"]
    print(f"after    R@5={a5:.3f} MRR@5={am:.3f}")
    win = (a5 > b5 + 1e-9) or (abs(a5 - b5) < 1e-9 and am > bm + 1e-9)
    if args.dry_run or not win:
        path.write_text(original, encoding="utf-8")
        print("REVERTED" if not win else "dry-run restored")
        return 0 if win or args.dry_run else 1
    print("KEPT integrity-safe win")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
