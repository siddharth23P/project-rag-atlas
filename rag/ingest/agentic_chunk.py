"""Agentic / smart chunking — LLM decides coherent splits (Phase 1).

Implements a cost-bounded variant of agentic chunking (IBM / Weaviate /
proposition-agent literature):

1. Split the PDF text on detected section headings (structure prior).
2. For each section (or char-window inside oversized sections), ask the chat
   model to return self-contained chunks under ``chunk_size``.
3. Fall back to recursive character split if the LLM call fails.

Full per-proposition assignment loops (one LLM call per sentence) are deferred —
too many calls for Phase 1 multi-doc ingest. This path is the practical
"LLM-as-chunker" used in agentic-RAG tutorials while staying on one embed model.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from rag.config import get_settings
from rag.ingest.embed import MissingOpenAIKeyError, require_openai_api_key
from rag.models.chunk import ChunkConfig

_WINDOW_HARD_CAP = 6000  # chars sent to the LLM per call (leave room for instructions)


class _AgenticPiece(BaseModel):
    title: str = Field(default="", description="Short topic label for the chunk.")
    text: str = Field(description="Verbatim span copied from the source section.")


class _AgenticResponse(BaseModel):
    chunks: list[_AgenticPiece] = Field(default_factory=list)


_SYSTEM = """You are a document chunking agent for scientific PDF RAG.
Split the given section into coherent retrieval chunks.

Rules:
- Copy chunk text VERBATIM from the source section — no paraphrasing, no
  lightly cleaned wording, no invented claims or citations.
- Each chunk must be self-contained enough to answer questions about its topic.
- Respect the max_chars budget per chunk (hard limit).
- Prefer natural topic boundaries (definitions, method steps, results) over
  mid-sentence cuts.
- If the section is already short enough, return a single chunk.
- Titles are short labels only (not new content).
- Return JSON matching the schema only.
"""


# Ablation / index diagnostics: counts of LLM vs recursive fallback windows.
_FALLBACK_STATS: dict[str, int] = {"llm_ok": 0, "llm_fallback": 0}


def reset_fallback_stats() -> None:
    _FALLBACK_STATS["llm_ok"] = 0
    _FALLBACK_STATS["llm_fallback"] = 0


def get_fallback_stats() -> dict[str, int]:
    return dict(_FALLBACK_STATS)


def _recursive_fallback(text: str, config: ChunkConfig) -> list[str]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.overlap,
        separators=config.separators,
        length_function=len,
        is_separator_regex=False,
    )
    out: list[str] = []
    for p in splitter.split_text(text):
        p = p.strip()
        if not p:
            continue
        # Hard-slice when separators cannot cut (e.g. unbroken runs).
        if len(p) <= config.chunk_size:
            out.append(p)
            continue
        step = max(1, config.chunk_size - config.overlap)
        for i in range(0, len(p), step):
            piece = p[i : i + config.chunk_size].strip()
            if piece:
                out.append(piece)
    return out


def _windows(text: str, max_chars: int = _WINDOW_HARD_CAP) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    # Prefer blank-line boundaries when carving windows.
    paras = re.split(r"\n\s*\n+", text)
    out: list[str] = []
    buf = ""
    for para in paras:
        para = para.strip()
        if not para:
            continue
        candidate = f"{buf}\n\n{para}".strip() if buf else para
        if len(candidate) <= max_chars:
            buf = candidate
            continue
        if buf:
            out.append(buf)
        if len(para) <= max_chars:
            buf = para
        else:
            # Hard slice long unbroken prose.
            for i in range(0, len(para), max_chars):
                out.append(para[i : i + max_chars])
            buf = ""
    if buf:
        out.append(buf)
    return out


def _llm_split_window(
    *,
    section_path: str,
    window: str,
    config: ChunkConfig,
    client: Any,
    model: str,
) -> list[tuple[str, str]]:
    """Return ``(section_path_or_title, text)`` pieces for one window."""
    user = (
        f"section_path: {section_path}\n"
        f"max_chars: {config.chunk_size}\n\n"
        f"SECTION TEXT:\n{window}"
    )
    try:
        # System message first (stable across windows) so supported models can
        # reuse prompt-prefix cache on repeated agentic splits.
        resp = client.chat.completions.create(
            model=model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _SYSTEM},
                {
                    "role": "user",
                    "content": user
                    + "\n\nRespond with JSON: "
                    '{"chunks":[{"title":"...","text":"..."}, ...]}',
                },
            ],
        )
        raw = resp.choices[0].message.content or "{}"
        data = json.loads(raw)
        parsed = _AgenticResponse.model_validate(data)
    except Exception as exc:  # noqa: BLE001 — fall back, never fake silent empty
        _FALLBACK_STATS["llm_fallback"] += 1
        print(
            f"agentic_chunk: LLM fallback for {section_path!r}: {exc}",
            flush=True,
        )
        return [
            (section_path, p) for p in _recursive_fallback(window, config)
        ]

    pieces: list[tuple[str, str]] = []
    for item in parsed.chunks:
        body = (item.text or "").strip()
        if not body:
            continue
        label = section_path
        if item.title.strip():
            label = f"{section_path} › {item.title.strip()}"
        # Enforce size: recursive-split oversized LLM outputs.
        if len(body) > config.chunk_size:
            for part in _recursive_fallback(body, config):
                pieces.append((label, part))
        else:
            pieces.append((label, body))

    if not pieces:
        _FALLBACK_STATS["llm_fallback"] += 1
        print(
            f"agentic_chunk: empty LLM JSON → fallback for {section_path!r}",
            flush=True,
        )
        return [(section_path, p) for p in _recursive_fallback(window, config)]
    _FALLBACK_STATS["llm_ok"] += 1
    return pieces


def agentic_pieces(
    text: str,
    config: ChunkConfig,
    *,
    sections: list[tuple[str, str]] | None = None,
) -> list[tuple[str | None, str]]:
    """LLM-guided chunk pieces with ``(section_path, text)`` tuples.

    Raises ``MissingOpenAIKeyError`` when the key is absent (vectors/chunks
    are never invented silently).
    """
    require_openai_api_key()
    settings = get_settings()

    from openai import OpenAI

    from rag.ingest.chunk import split_into_sections

    client = OpenAI(api_key=settings.openai_api_key)
    model = settings.openai_chat_model
    section_list = sections if sections is not None else split_into_sections(text)
    reset_fallback_stats()

    out: list[tuple[str | None, str]] = []
    for section_path, body in section_list:
        if not body.strip():
            continue
        for window in _windows(body):
            # Short sections: skip LLM when already under budget.
            if len(window) <= config.chunk_size and "\n\n" not in window.strip():
                prefix = f"[Section: {section_path}]\n"
                out.append((section_path, prefix + window))
                continue
            if len(window) <= config.chunk_size:
                # Still ask LLM when multi-paragraph — may keep as one or split.
                pass
            for path, piece in _llm_split_window(
                section_path=section_path,
                window=window,
                config=config,
                client=client,
                model=model,
            ):
                prefix = f"[Section: {path}]\n"
                out.append((path, prefix + piece.strip()))
    return out
