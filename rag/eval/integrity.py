"""Anti-cheat integrity checks for gold eval sets (Step 3 / Step 4 gate).

Metrics can be faked if gold ``chunk_ids`` are invented, empty, or point at
chunks that do not contain the claimed quote. These checks rebuild the
document's chunks from the PDF with the gold ``chunk_strategy_id`` and require:

1. Non-empty gold chunk id sets per question
2. ``relevant_chunk_ids`` consistent with union of anchor ``chunk_ids``
3. Every gold ``chunk_id`` exists in the rebuilt index
4. Every anchor quote appears **in full** (normalized) in at least one claimed chunk
   (no half-quote fallback — partial fabrication must fail)
5. multi_hop_within_doc questions list ≥2 distinct gold chunk ids
6. Approved questions must carry page + non-empty quote anchors

Recursive rebuilds are deterministic from the PDF. Agentic rebuilds prefer a
locked chunk snapshot under ``data/eval/locks/`` (Step 5) so integrity stays
stable without re-calling the chat model; live LLM rebuild is last resort.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from rag.config.paths import EVAL_DIR, meta_path_for, source_path_for
from rag.ingest.chunk import chunk_document
from rag.ingest.parse import extract_document_text
from rag.models.chunk import Chunk, ChunkConfig, ChunkStrategy
from rag.models.document_meta import DocumentMeta
from rag.models.eval_case import EvalCase, EvalSet, QuestionType


def normalize_for_match(text: str) -> str:
    """Collapse whitespace / unicode so PDF extract noise does not break matches."""
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", text)
    t = t.replace("\u00ad", "")
    t = t.lower()
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"[^\w\s√−–—/=.]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def parse_chunk_strategy_id(strategy_id: str) -> ChunkConfig:
    """Parse ``{strategy}_{version}_c{size}_o{overlap}_{sep_tag}`` into ChunkConfig.

    Supports recursive / fixed / section_aware / paragraph / agentic with ``std``.
    """
    m = re.fullmatch(
        r"(fixed|recursive|section_aware|paragraph|agentic)_(v\d+)_c(\d+)_o(\d+)_(std|custom)",
        strategy_id.strip(),
    )
    if not m:
        raise ValueError(f"unparseable chunk_strategy_id: {strategy_id!r}")
    strategy_s, version, size_s, overlap_s, sep_tag = m.groups()
    if sep_tag != "std":
        raise ValueError(
            f"integrity rebuild only supports sep_tag=std, got {strategy_id!r}"
        )
    return ChunkConfig(
        strategy=ChunkStrategy(strategy_s),
        chunk_size=int(size_s),
        overlap=int(overlap_s),
        strategy_version=version,
    )


def locked_chunks_path(doc_id: str, strategy_id: str) -> Path:
    """Path for a Step 5 locked chunk snapshot used by agentic integrity."""
    from rag.config.paths import doc_id_to_slug

    safe_sid = strategy_id.replace("/", "_")
    return EVAL_DIR / "locks" / f"{safe_sid}_{doc_id_to_slug(doc_id)}.chunks.json"


def load_locked_chunks(doc_id: str, strategy_id: str) -> list[Chunk] | None:
    path = locked_chunks_path(doc_id, strategy_id)
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"locked chunks file must be a list: {path}")
    return [Chunk.model_validate(item) for item in raw]


def save_locked_chunks(doc_id: str, strategy_id: str, chunks: list[Chunk]) -> Path:
    path = locked_chunks_path(doc_id, strategy_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [c.model_dump(mode="json") for c in chunks]
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def rebuild_chunks_for_doc(
    doc_id: str,
    strategy_id: str,
    *,
    pdf_path: Path | None = None,
    meta_path: Path | None = None,
    embed_model: str = "integrity-check",
    prefer_lock: bool = True,
) -> list[Chunk]:
    """Extract source text and chunk with the gold strategy (no embedding / Qdrant).

    For agentic strategies, prefer the locked snapshot when present so quote
    checks stay deterministic across CI / re-validate without chat drift.
    Accepts PDF or ``.txt`` URL-doc extracts (``source_path_for``).
    """
    if prefer_lock:
        locked = load_locked_chunks(doc_id, strategy_id)
        if locked is not None:
            return locked

    source = pdf_path or source_path_for(doc_id)
    meta_p = meta_path or meta_path_for(doc_id)
    if not source.is_file():
        raise FileNotFoundError(f"source missing for integrity check: {source}")
    if not meta_p.is_file():
        raise FileNotFoundError(f"metadata missing for integrity check: {meta_p}")
    meta = DocumentMeta.model_validate_json(meta_p.read_text(encoding="utf-8"))
    if meta.doc_id != doc_id:
        raise ValueError(f"meta doc_id {meta.doc_id!r} != eval doc_id {doc_id!r}")
    cfg = parse_chunk_strategy_id(strategy_id)
    if cfg.strategy_id() != strategy_id:
        raise ValueError(
            f"strategy_id round-trip mismatch: parsed {cfg.strategy_id()!r} != {strategy_id!r}"
        )
    text = extract_document_text(source)
    if not text.strip():
        raise ValueError(f"empty source text extract: {source}")
    return chunk_document(text, meta, cfg, embed_model=embed_model)


@dataclass
class IntegrityIssue:
    level: str  # error | warning
    question_id: str | None
    code: str
    message: str


@dataclass
class IntegrityReport:
    doc_id: str
    strategy_id: str
    n_chunks: int
    issues: list[IntegrityIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(i.level == "error" for i in self.issues)

    def add(
        self,
        level: str,
        code: str,
        message: str,
        *,
        question_id: str | None = None,
    ) -> None:
        self.issues.append(
            IntegrityIssue(
                level=level, question_id=question_id, code=code, message=message
            )
        )


def _anchor_chunk_union(case: EvalCase) -> list[str]:
    seen: list[str] = []
    for anchor in case.relevant_anchors:
        for cid in anchor.chunk_ids:
            if cid not in seen:
                seen.append(cid)
    return seen


def _quote_in_chunk(quote: str, chunk_text: str) -> bool:
    """Require the full normalized quote to appear in the claimed chunk.

    Half-quote fallbacks were removed: a fabricated long tail (or head) must
    not pass integrity when only one half happens to overlap the chunk text.
    """
    needle = normalize_for_match(quote)
    hay = normalize_for_match(chunk_text)
    if not needle:
        return False
    return needle in hay


def check_case_against_chunks(
    case: EvalCase,
    chunk_map: dict[str, Chunk],
    report: IntegrityReport,
) -> None:
    """Validate one question; append errors/warnings onto ``report``."""
    qid = case.question_id
    anchor_ids = _anchor_chunk_union(case)
    flat = list(case.relevant_chunk_ids)

    if not anchor_ids:
        report.add(
            "error",
            "empty_gold_chunk_ids",
            "no chunk_ids on any relevant_anchor — metrics would be undefined/fakeable",
            question_id=qid,
        )
    if not flat:
        report.add(
            "error",
            "empty_relevant_chunk_ids",
            "relevant_chunk_ids empty after flatten — reject",
            question_id=qid,
        )

    if flat and anchor_ids and set(flat) != set(anchor_ids):
        report.add(
            "error",
            "chunk_id_inconsistency",
            f"relevant_chunk_ids {flat} != anchor union {anchor_ids}",
            question_id=qid,
        )

    for cid in set(flat) | set(anchor_ids):
        if cid not in chunk_map:
            report.add(
                "error",
                "unknown_chunk_id",
                f"gold chunk_id {cid!r} not in rebuilt index "
                f"({report.strategy_id}, n={report.n_chunks})",
                question_id=qid,
            )

    for i, anchor in enumerate(case.relevant_anchors):
        if case.human_approved:
            if anchor.page is None:
                report.add(
                    "error",
                    "approved_missing_page",
                    f"anchor[{i}] approved question missing page",
                    question_id=qid,
                )
            if not (anchor.quote and anchor.quote.strip()):
                report.add(
                    "error",
                    "approved_missing_quote",
                    f"anchor[{i}] approved question missing quote",
                    question_id=qid,
                )
            if not anchor.chunk_ids:
                report.add(
                    "error",
                    "approved_missing_chunk_ids",
                    f"anchor[{i}] approved question missing chunk_ids",
                    question_id=qid,
                )

        quote = (anchor.quote or "").strip()
        if quote and anchor.chunk_ids:
            hits = [
                cid
                for cid in anchor.chunk_ids
                if cid in chunk_map and _quote_in_chunk(quote, chunk_map[cid].text)
            ]
            if not hits:
                report.add(
                    "error",
                    "quote_not_in_claimed_chunks",
                    f"anchor[{i}] quote not found in claimed chunks {anchor.chunk_ids}",
                    question_id=qid,
                )

    if case.question_type == QuestionType.multi_hop_within_doc:
        distinct = set(anchor_ids) or set(flat)
        if len(distinct) < 2:
            report.add(
                "error",
                "multi_hop_single_chunk",
                "multi_hop_within_doc needs ≥2 distinct gold chunk_ids "
                "(otherwise single-chunk retrieval fakes multi-hop)",
                question_id=qid,
            )


def validate_eval_integrity(
    eval_set: EvalSet,
    *,
    chunks: list[Chunk] | None = None,
    pdf_path: Path | None = None,
    meta_path: Path | None = None,
) -> IntegrityReport:
    """Run anti-cheat checks; return report (``ok`` False if any error)."""
    report = IntegrityReport(
        doc_id=eval_set.doc_id,
        strategy_id=eval_set.chunk_strategy_id,
        n_chunks=0,
    )

    if not eval_set.chunk_strategy_id.strip():
        report.add("error", "missing_strategy_id", "chunk_strategy_id is required")
        return report

    if not (8 <= len(eval_set.questions) <= 15):
        report.add(
            "warning",
            "question_count",
            f"expected 8–15 questions, got {len(eval_set.questions)}",
        )

    types = {q.question_type for q in eval_set.questions}
    if QuestionType.multi_hop_within_doc not in types:
        report.add(
            "warning",
            "missing_multi_hop",
            "no multi_hop_within_doc question",
        )

    try:
        rebuilt = chunks or rebuild_chunks_for_doc(
            eval_set.doc_id,
            eval_set.chunk_strategy_id,
            pdf_path=pdf_path,
            meta_path=meta_path,
        )
    except Exception as exc:  # noqa: BLE001 — surface as integrity error
        report.add("error", "rebuild_failed", str(exc))
        return report

    report.n_chunks = len(rebuilt)
    if report.n_chunks == 0:
        report.add("error", "empty_index", "rebuilt chunk index is empty")
        return report

    chunk_map = {c.chunk_id: c for c in rebuilt}
    for case in eval_set.questions:
        check_case_against_chunks(case, chunk_map, report)

    if eval_set.human_approved and not all(q.human_approved for q in eval_set.questions):
        report.add(
            "error",
            "file_approval_inconsistent",
            "EvalSet.human_approved=true but some questions are unapproved",
        )

    return report
