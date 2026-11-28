"""Map gold quote/section anchors onto chunk ids after a strategy change.

Chunk boundaries invalidate stored ``relevant_chunk_ids``. Phase 1 gold keeps
page/section/quote anchors; this module remaps quotes onto the current chunk
list so classic @k stays comparable across ablations.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from rag.models.chunk import Chunk
from rag.models.eval_case import EvalCase, EvalSet


def normalize_for_match(text: str) -> str:
    """Collapse whitespace / unicode so PDF extract noise does not break matches."""
    if not text:
        return ""
    # Normalize unicode (PDF often has √ / − variants close to gold)
    t = unicodedata.normalize("NFKC", text)
    t = t.replace("\u00ad", "")  # soft hyphen
    t = t.lower()
    t = re.sub(r"\s+", " ", t).strip()
    # Drop common punctuation that PDF extraction mangles
    t = re.sub(r"[^\w\s√−–—/=.]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


@dataclass(frozen=True)
class RemapResult:
    """Per-question remapped gold ids + match diagnostics."""

    question_id: str
    chunk_ids: list[str]
    unmatched_quotes: list[str]
    matched_via: list[str]  # quote | section | none


def find_chunks_for_quote(quote: str, chunks: list[Chunk]) -> list[str]:
    """Return chunk_ids whose text contains the normalized quote (substring).

    Exact normalized substring first; if that misses every chunk, retry with the
    longest contiguous half of the quote (PDF line-wrap often breaks mid-span).
    """
    needle = normalize_for_match(quote)
    if not needle:
        return []

    def _scan(n: str) -> list[str]:
        found: list[str] = []
        for ch in chunks:
            if n in normalize_for_match(ch.text):
                found.append(ch.chunk_id)
        return found

    hits = _scan(needle)
    if hits:
        return hits
    # Fallback: longest half (keeps rare phrases without flooding on stopwords)
    words = needle.split()
    if len(words) >= 8:
        half = " ".join(words[: max(4, len(words) // 2)])
        hits = _scan(half)
        if hits:
            return hits
        half2 = " ".join(words[-(max(4, len(words) // 2)) :])
        return _scan(half2)
    return []


def find_chunks_for_section(section: str, chunks: list[Chunk]) -> list[str]:
    """Match by ``section_path`` (exact or suffix) when quotes miss."""
    if not section:
        return []
    target = section.strip().lower()
    hits: list[str] = []
    for ch in chunks:
        path = (ch.section_path or "").strip().lower()
        if not path:
            continue
        if path == target or path.endswith(target) or target.endswith(path):
            hits.append(ch.chunk_id)
    return hits


def remap_case(case: EvalCase, chunks: list[Chunk]) -> RemapResult:
    """Remap one question's anchors onto ``chunks``."""
    ids: list[str] = []
    unmatched: list[str] = []
    via: list[str] = []

    for anchor in case.relevant_anchors:
        matched: list[str] = []
        how = "none"
        if anchor.quote:
            matched = find_chunks_for_quote(anchor.quote, chunks)
            if matched:
                how = "quote"
        if not matched and anchor.section:
            matched = find_chunks_for_section(anchor.section, chunks)
            if matched:
                how = "section"
        if not matched and anchor.chunk_ids:
            # Last resort: keep prior ids only if they still exist in this index
            live = {c.chunk_id for c in chunks}
            matched = [cid for cid in anchor.chunk_ids if cid in live]
            if matched:
                how = "prior_id"
        if not matched and anchor.quote:
            unmatched.append(anchor.quote)
        via.append(how)
        for cid in matched:
            if cid not in ids:
                ids.append(cid)

    return RemapResult(
        question_id=case.question_id,
        chunk_ids=ids,
        unmatched_quotes=unmatched,
        matched_via=via,
    )


def remap_eval_set(
    eval_set: EvalSet,
    chunks: list[Chunk],
    *,
    cases: list[EvalCase] | None = None,
) -> dict[str, list[str]]:
    """Return ``{question_id: remapped_chunk_ids}`` for the given cases."""
    target = cases if cases is not None else list(eval_set.questions)
    return {r.question_id: r.chunk_ids for r in (remap_case(c, chunks) for c in target)}


def remap_diagnostics(
    eval_set: EvalSet,
    chunks: list[Chunk],
    *,
    cases: list[EvalCase] | None = None,
) -> list[RemapResult]:
    target = cases if cases is not None else list(eval_set.questions)
    return [remap_case(c, chunks) for c in target]
