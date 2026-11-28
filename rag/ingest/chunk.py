"""Document chunking — Phase 1 starts with recursive character split."""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.models.chunk import Chunk, ChunkConfig, ChunkStrategy
from rag.models.document_meta import DocumentMeta


def estimate_tokens(text: str) -> int:
    """Best-effort token estimate via tiktoken; falls back to ~4 chars/token."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:  # noqa: BLE001
        return max(1, len(text) // 4)


def chunk_document(
    text: str,
    meta: DocumentMeta,
    config: ChunkConfig,
    *,
    embed_model: str,
) -> list[Chunk]:
    """Split full document text into Chunk records with inherited metadata."""
    if config.strategy != ChunkStrategy.recursive:
        raise NotImplementedError(
            f"Strategy {config.strategy.value!r} not implemented in Step 2; "
            "use recursive (section_aware comes in Step 5 ablation)."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.overlap,
        separators=config.separators,
        length_function=len,
        is_separator_regex=False,
    )
    pieces = splitter.split_text(text)
    strategy_id = config.strategy_id()
    # DATETIME payload index expects RFC3339; date-only strings are brittle for range filters.
    if meta.published_date:
        published = f"{meta.published_date.isoformat()}T00:00:00Z"
    else:
        published = None
    paper_type = meta.paper_type.value if meta.paper_type else None

    chunks: list[Chunk] = []
    ordinal = 0
    for piece in pieces:
        cleaned = piece.strip()
        if len(cleaned) < config.min_chunk_chars:
            continue
        # Strategy in chunk_id → stable distinct point ids across ablations (Step 5).
        chunk_id = f"{meta.doc_id}::{strategy_id}::c{ordinal:04d}"
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                doc_id=meta.doc_id,
                ordinal=ordinal,
                text=cleaned,
                section_path=None,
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
