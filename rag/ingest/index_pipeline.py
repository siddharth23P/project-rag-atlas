"""Index pipeline: load meta+PDF → chunk → embed → upsert → update chunk_strategy_id."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag.config import get_settings
from rag.config.paths import meta_path_for, source_path_for
from rag.ingest.chunk import chunk_document
from rag.ingest.embed import MissingOpenAIKeyError, embed_texts, require_openai_api_key
from rag.ingest.parse import extract_document_text
from rag.models.chunk import Chunk, ChunkConfig, ChunkStrategy
from rag.models.document_meta import DocumentMeta
from rag.observability.langfuse_tracing import traced_span
from rag.retrieve.qdrant_ops import (
    collection_point_count,
    ensure_collection,
    get_qdrant_client,
    upsert_chunks,
)


@dataclass
class IndexResult:
    doc_id: str
    chunk_strategy_id: str
    chunk_count: int
    points_upserted: int
    collection_points: int
    meta_path: Path
    blocked: str | None = None
    skipped: bool = False
    skip_reason: str | None = None
    chunks: list[Chunk] = field(default_factory=list, repr=False)


def load_meta(doc_id: str) -> DocumentMeta:
    path = meta_path_for(doc_id)
    if not path.exists():
        raise FileNotFoundError(f"Missing DocumentMeta JSON: {path}")
    return DocumentMeta.model_validate_json(path.read_text(encoding="utf-8"))


def update_meta_chunk_strategy(meta: DocumentMeta, strategy_id: str) -> Path:
    """Set chunk_strategy_id on disk without clobbering other human fields."""
    path = meta_path_for(meta.doc_id)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else meta.to_json_dict()
    if data.get("human_locked") and data.get("chunk_strategy_id") not in ("", strategy_id):
        # Still allow setting strategy id at index time — that field is pipeline-owned.
        pass
    data["chunk_strategy_id"] = strategy_id
    # Keep pydantic validation
    updated = DocumentMeta.model_validate(data)
    path.write_text(
        json.dumps(updated.to_json_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def _chunks_from_lock(
    doc_id: str,
    strategy_id: str,
    *,
    embed_model: str,
) -> list[Chunk]:
    """Load the Step 5 locked snapshot (coverage chunks included) for formal @k."""
    from rag.eval.integrity import load_locked_chunks, locked_chunks_path
    from rag.ingest.chunk import rfc3339_date

    locked = load_locked_chunks(doc_id, strategy_id)
    if locked is None:
        raise FileNotFoundError(
            f"locked chunks missing for formal index: {locked_chunks_path(doc_id, strategy_id)}"
        )
    out: list[Chunk] = []
    for ch in locked:
        data = ch.model_dump()
        data["published_date"] = rfc3339_date(data.get("published_date"))
        data["embed_model"] = embed_model
        out.append(Chunk.model_validate(data))
    return out


def run_index(
    doc_id: str,
    *,
    config: ChunkConfig | None = None,
    replace_doc_points: bool = True,
    use_locked_chunks: bool = False,
    use_batch: bool | None = None,
    force: bool = False,
) -> IndexResult:
    """Full index path for one document. Does not fake embeddings if key missing.

    ``use_locked_chunks=True`` upserts the tracked agentic lock snapshot (incl.
    coverage chunks) so approved-gold ids match Qdrant — required for formal @k.

    ``use_batch=True`` (or ``OPENAI_USE_BATCH=1``) embeds via OpenAI Batch API when
    chunk count meets ``OPENAI_BATCH_MIN_ITEMS`` — prefer for multi-doc
    ``--from-lock`` Wave E indexing; keep sync for interactive smoke.

    ``force=False`` (default): if the shared collection already has points for
    this ``doc_id`` + ``chunk_strategy_id`` + ``embed_model``, skip
    chunk/embed/upsert so parallel agents do not re-embed. Scoped like
    ``replace_doc_points`` (hard rule 6) so another strategy's leftovers cannot
    block a correct ``--from-lock`` agentic index. Pass ``force=True`` / ``--force``
    to replace.
    """
    settings = get_settings()
    config = config or ChunkConfig()
    strategy_id = config.strategy_id()
    embed_model = settings.openai_embedding_model
    meta = load_meta(doc_id)
    source = source_path_for(doc_id)
    if not source.exists():
        raise FileNotFoundError(f"Missing source artifact (PDF or .txt): {source}")

    root_meta: dict[str, Any] = {
        "run_type": "ingest",
        "doc_id": doc_id,
        "chunk_strategy_id": strategy_id,
        "embed_model": embed_model,
        "use_locked_chunks": use_locked_chunks,
        "force": force,
    }

    # Shared Qdrant: skip re-embed when this doc+strategy+embed already present.
    if not force:
        client = get_qdrant_client()
        ensure_collection(client)
        existing = collection_point_count(
            client,
            doc_id=doc_id,
            chunk_strategy_id=strategy_id,
            embed_model=embed_model,
        )
        if existing > 0:
            total = collection_point_count(client)
            reason = (
                f"skip: collection already has {existing} point(s) for "
                f"doc_id={doc_id} strategy={strategy_id} embed_model={embed_model}; "
                "pass --force to re-embed/replace"
            )
            return IndexResult(
                doc_id=doc_id,
                chunk_strategy_id=strategy_id,
                chunk_count=0,
                points_upserted=0,
                collection_points=total,
                meta_path=meta_path_for(doc_id),
                skipped=True,
                skip_reason=reason,
            )

    # Agentic live split needs the chat API; lock path skips chat (embed still required).
    if config.strategy == ChunkStrategy.agentic and not use_locked_chunks:
        try:
            require_openai_api_key()
        except MissingOpenAIKeyError as exc:
            return IndexResult(
                doc_id=doc_id,
                chunk_strategy_id=strategy_id,
                chunk_count=0,
                points_upserted=0,
                collection_points=-1,
                meta_path=meta_path_for(doc_id),
                blocked=str(exc),
            )

    with traced_span(
        "chunk.split",
        trace_name="step2-index",
        metadata=root_meta,
        tags=["step2", "index", doc_id],
        input={
            "source": str(source),
            "strategy": config.strategy.value,
            "use_locked_chunks": use_locked_chunks,
        },
    ) as span:
        if use_locked_chunks:
            chunks = _chunks_from_lock(
                doc_id,
                strategy_id,
                embed_model=settings.openai_embedding_model,
            )
            text_chars = sum(len(c.text) for c in chunks)
        else:
            text = extract_document_text(source)
            text_chars = len(text)
            try:
                chunks = chunk_document(
                    text,
                    meta,
                    config,
                    embed_model=settings.openai_embedding_model,
                )
            except MissingOpenAIKeyError as exc:
                return IndexResult(
                    doc_id=doc_id,
                    chunk_strategy_id=strategy_id,
                    chunk_count=0,
                    points_upserted=0,
                    collection_points=-1,
                    meta_path=meta_path_for(doc_id),
                    blocked=str(exc),
                )
        span.update(
            output={
                "chunk_count": len(chunks),
                "text_chars": text_chars,
                "strategy_id": strategy_id,
                "from_lock": use_locked_chunks,
            }
        )

    # Hard stop before any fake vectors
    try:
        require_openai_api_key()
    except MissingOpenAIKeyError as exc:
        return IndexResult(
            doc_id=doc_id,
            chunk_strategy_id=strategy_id,
            chunk_count=len(chunks),
            points_upserted=0,
            collection_points=-1,
            meta_path=meta_path_for(doc_id),
            blocked=str(exc),
            chunks=chunks,
        )

    with traced_span(
        "embed.batch",
        trace_name="step2-index-embed",
        metadata=root_meta,
        tags=["step2", "embed", doc_id],
        input={"n": len(chunks), "use_batch": use_batch},
    ) as span:
        vectors = embed_texts([c.text for c in chunks], use_batch=use_batch)
        span.update(output={"embedded": len(vectors), "dim": len(vectors[0]) if vectors else 0})

    client = get_qdrant_client()
    ensure_collection(client)

    if replace_doc_points:
        # Drop prior points for this doc + strategy so ablations can coexist.
        from qdrant_client.http import models as qm

        client.delete(
            collection_name=settings.qdrant_collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(
                    must=[
                        qm.FieldCondition(
                            key="doc_id", match=qm.MatchValue(value=doc_id)
                        ),
                        qm.FieldCondition(
                            key="chunk_strategy_id",
                            match=qm.MatchValue(value=strategy_id),
                        ),
                    ]
                )
            ),
        )

    with traced_span(
        "qdrant.upsert",
        trace_name="step2-index-upsert",
        metadata=root_meta,
        tags=["step2", "upsert", doc_id],
        input={"n": len(chunks)},
    ) as span:
        n = upsert_chunks(chunks, vectors, client=client)
        total = collection_point_count(client)
        span.update(output={"upserted": n, "collection_points": total})

    meta_path = update_meta_chunk_strategy(meta, strategy_id)
    return IndexResult(
        doc_id=doc_id,
        chunk_strategy_id=strategy_id,
        chunk_count=len(chunks),
        points_upserted=n,
        collection_points=total,
        meta_path=meta_path,
        chunks=chunks,
    )
