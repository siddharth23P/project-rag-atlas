"""Document chunking — recursive, fixed, section-aware, and paragraph strategies."""

from __future__ import annotations

import re
from datetime import date, datetime, timezone

from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

from rag.models.chunk import Chunk, ChunkConfig, ChunkStrategy
from rag.models.document_meta import DocumentMeta

# Academic PDF headings: Abstract / numbered sections / References.
# Requires a letter after the number so table rows like "1 512 512 …" are skipped.
_SECTION_HEADING_RE = re.compile(
    r"^(?:"
    r"Abstract|References|Acknowledgement?s|"
    r"Appendix(?:\s+[A-Z0-9]+)?"
    r"|"
    r"\d+(?:\.\d+)*\s+[A-Z][\w\-]*(?:\s+[\w\-/,&:()]+)*"
    r")\s*$"
)
# Markdown ATX headings from HTML docs extracts / URL concatenations.
_MD_HEADING_RE = re.compile(r"^(#{1,3})\s+(\S.*)$")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")


def estimate_tokens(text: str) -> int:
    """Best-effort token estimate via tiktoken; falls back to ~4 chars/token."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:  # noqa: BLE001
        return max(1, len(text) // 4)


def _heading_path(line: str) -> str | None:
    """Return section_path if ``line`` is a heading, else None."""
    s = line.strip()
    if not s or len(s) > 120:
        return None
    md = _MD_HEADING_RE.match(s)
    if md:
        return md.group(2).strip()
    if _SECTION_HEADING_RE.match(s):
        return s
    return None


def _is_heading(line: str) -> bool:
    return _heading_path(line) is not None


def split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split document text into ``(section_path, body)`` pairs.

    Preamble before the first heading is labeled ``Preamble``. Bodies exclude
    the heading line itself (heading is carried via ``section_path``).
    """
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_path = "Preamble"
    current_lines: list[str] = []

    for line in lines:
        path = _heading_path(line)
        if path is not None:
            if current_lines and any(ln.strip() for ln in current_lines):
                sections.append((current_path, current_lines))
            current_path = path
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines and any(ln.strip() for ln in current_lines):
        sections.append((current_path, current_lines))

    return [(path, "\n".join(body_lines).strip()) for path, body_lines in sections if body_lines]


def _recursive_splitter(config: ChunkConfig) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.overlap,
        separators=config.separators,
        length_function=len,
        is_separator_regex=False,
    )


def _fixed_splitter(config: ChunkConfig) -> CharacterTextSplitter:
    return CharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.overlap,
        separator="",
        length_function=len,
        is_separator_regex=False,
    )


def _pack_paragraphs(text: str, config: ChunkConfig) -> list[str]:
    """Pack blank-line paragraphs up to ``chunk_size`` (structure-lite packing).

    Oversized single paragraphs fall back to the recursive splitter. Overlap is
    applied only when the recursive fallback splits a long paragraph — packing
    itself does not slide-window across paragraph boundaries (PDF-structure
    guidance: overlap mainly repairs mid-sentence cuts).
    """
    paras = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(text) if p.strip()]
    if not paras:
        return []

    splitter = _recursive_splitter(config)
    out: list[str] = []
    buf = ""

    def _flush(block: str) -> None:
        block = block.strip()
        if not block:
            return
        if len(block) <= config.chunk_size:
            out.append(block)
            return
        out.extend(splitter.split_text(block))

    for para in paras:
        if not buf:
            buf = para
            continue
        candidate = f"{buf}\n\n{para}"
        if len(candidate) <= config.chunk_size:
            buf = candidate
        else:
            _flush(buf)
            buf = para
    _flush(buf)
    return out


def _pieces_for_strategy(text: str, config: ChunkConfig) -> list[tuple[str | None, str]]:
    """Return ``(section_path, piece_text)`` tuples ready for Chunk construction."""
    if config.strategy == ChunkStrategy.recursive:
        return [(None, p) for p in _recursive_splitter(config).split_text(text)]

    if config.strategy == ChunkStrategy.fixed:
        return [(None, p) for p in _fixed_splitter(config).split_text(text)]

    if config.strategy == ChunkStrategy.paragraph:
        return [(None, p) for p in _pack_paragraphs(text, config)]

    if config.strategy == ChunkStrategy.section_aware:
        # Prefer zero/low overlap inside sections; config.overlap still applies
        # when a section is recursively split.
        splitter = _recursive_splitter(config)
        out: list[tuple[str | None, str]] = []
        for section_path, body in split_into_sections(text):
            if not body.strip():
                continue
            # Prefix so the embedding sees real structure (techniques research).
            prefix = f"[Section: {section_path}]\n"
            if len(body) <= config.chunk_size:
                out.append((section_path, prefix + body))
            else:
                for piece in splitter.split_text(body):
                    out.append((section_path, prefix + piece))
        return out

    if config.strategy == ChunkStrategy.agentic:
        # Lazy import avoids circular import at module load.
        from rag.ingest.agentic_chunk import agentic_pieces

        return agentic_pieces(text, config, sections=split_into_sections(text))

    raise NotImplementedError(f"Strategy {config.strategy.value!r} is not implemented")


def rfc3339_date(value: date | str | None) -> str | None:
    """Normalize a date / ISO date string to RFC3339 UTC midnight for DATETIME indexes."""
    if value is None:
        return None
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
    s = str(value).strip()
    if not s:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return f"{s}T00:00:00Z"
    # Already timestamp-like — force Zulu if offset-naive date-time.
    if s.endswith("Z") or re.search(r"[+-]\d{2}:\d{2}$", s):
        return s
    if "T" in s:
        return f"{s}Z" if not s.endswith("Z") else s
    return s


def chunk_document(
    text: str,
    meta: DocumentMeta,
    config: ChunkConfig,
    *,
    embed_model: str,
) -> list[Chunk]:
    """Split full document text into Chunk records with inherited metadata."""
    pieces = _pieces_for_strategy(text, config)
    strategy_id = config.strategy_id()
    published = rfc3339_date(meta.published_date)
    paper_type = meta.paper_type.value if meta.paper_type else None

    chunks: list[Chunk] = []
    ordinal = 0
    for section_path, piece in pieces:
        cleaned = piece.strip()
        if len(cleaned) < config.min_chunk_chars:
            continue
        chunk_id = f"{meta.doc_id}::c{ordinal:04d}"
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                doc_id=meta.doc_id,
                ordinal=ordinal,
                text=cleaned,
                section_path=section_path,
                token_estimate=estimate_tokens(cleaned),
                title=meta.title,
                topics=list(meta.topics),
                paper_type=paper_type,
                published_date=published,
                chunk_strategy_id=strategy_id,
                embed_model=embed_model,
            )
        )
        ordinal += 1
    return chunks
