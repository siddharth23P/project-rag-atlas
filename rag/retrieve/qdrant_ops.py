"""Qdrant collection ensure, upsert, and filtered search."""

from __future__ import annotations

import hashlib
import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from rag.config import get_settings
from rag.models.chunk import Chunk

# Same indexes as scripts/smoke_step0.py — keep in sync.
PAYLOAD_INDEXES: list[tuple[str, qm.PayloadSchemaType]] = [
    ("doc_id", qm.PayloadSchemaType.KEYWORD),
    ("topics", qm.PayloadSchemaType.KEYWORD),
    ("paper_type", qm.PayloadSchemaType.KEYWORD),
    ("chunk_strategy_id", qm.PayloadSchemaType.KEYWORD),
    ("published_date", qm.PayloadSchemaType.DATETIME),
    ("embed_model", qm.PayloadSchemaType.KEYWORD),
    # C1 hybrid lexical: gated special-token MatchAny (backfill via scripts/backfill_special_tokens.py)
    ("special_tokens", qm.PayloadSchemaType.KEYWORD),
]

VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "lexical"


def normalize_qdrant_url(url: str) -> str:
    """Ensure HTTPS Cloudflare / reverse-proxy URLs use port 443.

    ``qdrant-client`` defaults a port-less URL to **6333**, which breaks
    HTTPS tunnels that terminate on 443 (e.g. ``*.trycloudflare.com``).
    """
    from urllib.parse import urlparse, urlunparse

    raw = (url or "").strip().rstrip("/")
    if not raw:
        return raw
    parsed = urlparse(raw)
    if parsed.scheme == "https" and parsed.port is None and parsed.hostname:
        # urlparse omits :443 from .port; rebuild with explicit 443 so the
        # client does not fall back to 6333.
        netloc = parsed.hostname
        if parsed.username:
            auth = parsed.username
            if parsed.password:
                auth += f":{parsed.password}"
            netloc = f"{auth}@{netloc}"
        netloc = f"{netloc}:443"
        return urlunparse(
            (parsed.scheme, netloc, parsed.path, parsed.params, parsed.query, parsed.fragment)
        ).rstrip("/")
    return raw


def get_qdrant_client() -> QdrantClient:
    """Build a Qdrant client for ``QDRANT_URL``.

    qdrant-client defaults ``port=6333`` even when ``url`` is ``https://host``
    with no explicit port. Shared Cloudflare HTTPS tunnels only terminate on
    443, so we pin ``port=443`` / ``https=True`` in that case.
    """
    settings = get_settings()
    return QdrantClient(
        url=normalize_qdrant_url(settings.qdrant_url),
        api_key=settings.qdrant_api_key or None,
        timeout=60,
        check_compatibility=False,
        prefer_grpc=False,
    )


def _ensure_payload_indexes(client: QdrantClient, name: str) -> list[str]:
    """Create any missing PAYLOAD_INDEXES entries. Returns newly created field names."""
    info = client.get_collection(name)
    existing = set((info.payload_schema or {}).keys())
    created: list[str] = []
    for field_name, schema in PAYLOAD_INDEXES:
        if field_name in existing:
            continue
        client.create_payload_index(
            collection_name=name,
            field_name=field_name,
            field_schema=schema,
        )
        created.append(field_name)
    return created


def ensure_collection(
    client: QdrantClient | None = None,
    *,
    name: str | None = None,
    dim: int | None = None,
) -> str:
    """Create dense collection if missing; always re-ensure payload indexes.

    Returns ``created:<name>``, ``exists:<name>``, or
    ``exists:<name>+indexes:<fields>`` when indexes were backfilled.
    """
    settings = get_settings()
    client = client or get_qdrant_client()
    name = name or settings.qdrant_collection
    dim = dim or settings.embedding_dim

    existing = {c.name for c in client.get_collections().collections}
    if name not in existing:
        client.create_collection(
            collection_name=name,
            vectors_config={
                VECTOR_NAME: qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
            },
        )
        _ensure_payload_indexes(client, name)
        return f"created:{name}"

    created = _ensure_payload_indexes(client, name)
    if created:
        return f"exists:{name}+indexes:{','.join(created)}"
    return f"exists:{name}"


def point_id_for(chunk_id: str, *, chunk_strategy_id: str = "") -> str:
    """Stable UUID from strategy + chunk_id (strategies can share ordinals)."""
    key = f"{chunk_strategy_id}|{chunk_id}" if chunk_strategy_id else chunk_id
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
    return str(uuid.UUID(digest[:32]))


def upsert_chunks(
    chunks: list[Chunk],
    vectors: list[list[float]],
    *,
    client: QdrantClient | None = None,
    collection: str | None = None,
) -> int:
    """Upsert chunk points. Returns number of points written."""
    if len(chunks) != len(vectors):
        raise ValueError("chunks/vectors length mismatch")
    settings = get_settings()
    client = client or get_qdrant_client()
    collection = collection or settings.qdrant_collection
    ensure_collection(client, name=collection, dim=len(vectors[0]) if vectors else None)

    points = [
        qm.PointStruct(
            id=point_id_for(ch.chunk_id, chunk_strategy_id=ch.chunk_strategy_id),
            vector={VECTOR_NAME: vec},
            payload=ch.payload(),
        )
        for ch, vec in zip(chunks, vectors, strict=True)
    ]
    # Batch upsert
    batch = 64
    for i in range(0, len(points), batch):
        client.upsert(collection_name=collection, points=points[i : i + batch])
    return len(points)


def build_filter(
    *,
    doc_id: str | None = None,
    topics: list[str] | None = None,
    paper_type: str | None = None,
    chunk_strategy_id: str | None = None,
    embed_model: str | None = None,
) -> qm.Filter | None:
    must: list[qm.FieldCondition] = []
    if doc_id:
        must.append(qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id)))
    if topics:
        # MatchAny: payload keyword list contains any of these
        must.append(qm.FieldCondition(key="topics", match=qm.MatchAny(any=topics)))
    if paper_type:
        must.append(
            qm.FieldCondition(key="paper_type", match=qm.MatchValue(value=paper_type))
        )
    if chunk_strategy_id:
        must.append(
            qm.FieldCondition(
                key="chunk_strategy_id", match=qm.MatchValue(value=chunk_strategy_id)
            )
        )
    if embed_model:
        must.append(
            qm.FieldCondition(key="embed_model", match=qm.MatchValue(value=embed_model))
        )
    if not must:
        return None
    return qm.Filter(must=must)


def _hit_dict(point_id: Any, score: float, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(point_id),
        "score": float(score),
        "chunk_id": payload.get("chunk_id"),
        "doc_id": payload.get("doc_id"),
        "ordinal": payload.get("ordinal"),
        "title": payload.get("title"),
        "topics": payload.get("topics"),
        "chunk_strategy_id": payload.get("chunk_strategy_id"),
        "text_preview": (payload.get("text") or "")[:240],
        "payload": payload,
    }


def search_chunks(
    query_vector: list[float],
    *,
    k: int = 5,
    doc_id: str | None = None,
    topics: list[str] | None = None,
    paper_type: str | None = None,
    chunk_strategy_id: str | None = None,
    embed_model: str | None = None,
    client: QdrantClient | None = None,
    collection: str | None = None,
    exact: bool = True,
) -> list[dict[str, Any]]:
    """Dense search with optional payload filters. Returns score + payload dicts."""
    settings = get_settings()
    client = client or get_qdrant_client()
    collection = collection or settings.qdrant_collection
    qfilter = build_filter(
        doc_id=doc_id,
        topics=topics,
        paper_type=paper_type,
        chunk_strategy_id=chunk_strategy_id,
        embed_model=embed_model,
    )
    # qdrant-client 1.13: query_points preferred; search still works.
    results = client.query_points(
        collection_name=collection,
        query=query_vector,
        using=VECTOR_NAME,
        query_filter=qfilter,
        limit=k,
        with_payload=True,
        search_params=qm.SearchParams(exact=exact) if exact else None,
    )
    return [
        _hit_dict(hit.id, float(hit.score or 0.0), dict(hit.payload or {}))
        for hit in results.points
    ]


def ensure_sparse_sidecar(
    client: QdrantClient | None = None,
    *,
    collection: str | None = None,
    sparse_name: str | None = None,
) -> str:
    """Ensure C2 sparse-only sidecar collection exists (idempotent).

    Qdrant 1.13 cannot add sparse vectors to an existing dense-only collection,
    so lexical sparse lives in ``retrieve_sparse_collection`` (default
    ``research_chunks_v1_lexical``) with matching point ids + filter payload.
    """
    from rag.retrieve.sparse_specials import SPARSE_VECTOR_NAME as DEFAULT_SPARSE

    settings = get_settings()
    client = client or get_qdrant_client()
    collection = collection or settings.retrieve_sparse_collection
    sparse_name = sparse_name or settings.retrieve_sparse_name or DEFAULT_SPARSE
    existing = {c.name for c in client.get_collections().collections}
    if collection in existing:
        info = client.get_collection(collection)
        sparse = {}
        if info.config and info.config.params:
            sparse = dict(getattr(info.config.params, "sparse_vectors", None) or {})
        if sparse_name in sparse:
            created = _ensure_payload_indexes(client, collection)
            if created:
                return f"exists:{collection}+indexes:{','.join(created)}"
            return f"exists:{collection}"
        # Rare: wrong schema — recreate empty (caller should re-backfill).
        client.delete_collection(collection)

    client.create_collection(
        collection_name=collection,
        vectors_config={},
        sparse_vectors_config={sparse_name: qm.SparseVectorParams()},
    )
    _ensure_payload_indexes(client, collection)
    return f"created:{collection}"


# Back-compat alias used by earlier E2 drafts.
ensure_sparse_vector = ensure_sparse_sidecar


def search_sparse_specials(
    query_sparse: qm.SparseVector,
    *,
    k: int = 30,
    doc_id: str | None = None,
    topics: list[str] | None = None,
    paper_type: str | None = None,
    chunk_strategy_id: str | None = None,
    embed_model: str | None = None,
    client: QdrantClient | None = None,
    collection: str | None = None,
    sparse_name: str | None = None,
) -> list[dict[str, Any]]:
    """C2 sparse search on sidecar specials-only collection (same filters as dense)."""
    from rag.retrieve.sparse_specials import SPARSE_VECTOR_NAME as DEFAULT_SPARSE

    settings = get_settings()
    client = client or get_qdrant_client()
    collection = collection or settings.retrieve_sparse_collection
    sparse_name = sparse_name or settings.retrieve_sparse_name or DEFAULT_SPARSE
    ensure_sparse_sidecar(client, collection=collection, sparse_name=sparse_name)
    qfilter = build_filter(
        doc_id=doc_id,
        topics=topics,
        paper_type=paper_type,
        chunk_strategy_id=chunk_strategy_id,
        embed_model=embed_model,
    )
    results = client.query_points(
        collection_name=collection,
        query=query_sparse,
        using=sparse_name,
        query_filter=qfilter,
        limit=k,
        with_payload=True,
    )
    return [
        _hit_dict(hit.id, float(hit.score or 0.0), dict(hit.payload or {}))
        for hit in results.points
    ]


def search_lexical_special_tokens(
    query_specials: list[str],
    *,
    k: int = 30,
    doc_id: str | None = None,
    topics: list[str] | None = None,
    paper_type: str | None = None,
    chunk_strategy_id: str | None = None,
    embed_model: str | None = None,
    client: QdrantClient | None = None,
    collection: str | None = None,
    scroll_limit: int | None = None,
) -> list[dict[str, Any]]:
    """C1 lexical: MatchAny on payload ``special_tokens``, score by overlap locally.

    Same metadata filter as dense. Returns up to ``k`` hits sorted by overlap desc.
    Empty ``query_specials`` → empty list (caller should skip the branch).
    """
    from rag.retrieve.special_tokens import score_token_overlap

    if not query_specials:
        return []
    settings = get_settings()
    client = client or get_qdrant_client()
    collection = collection or settings.qdrant_collection
    limit = scroll_limit or settings.retrieve_lex_scroll_limit

    base = build_filter(
        doc_id=doc_id,
        topics=topics,
        paper_type=paper_type,
        chunk_strategy_id=chunk_strategy_id,
        embed_model=embed_model,
    )
    special_cond = qm.FieldCondition(
        key="special_tokens",
        match=qm.MatchAny(any=list(query_specials)),
    )
    if base is None:
        qfilter = qm.Filter(must=[special_cond])
    else:
        must = list(base.must or [])
        must.append(special_cond)
        qfilter = qm.Filter(must=must)

    scored: list[dict[str, Any]] = []
    offset: Any = None
    fetched = 0
    while fetched < limit:
        batch_size = min(256, limit - fetched)
        points, offset = client.scroll(
            collection_name=collection,
            scroll_filter=qfilter,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        if not points:
            break
        for pt in points:
            payload = dict(pt.payload or {})
            chunk_specials = list(payload.get("special_tokens") or [])
            # Fallback: derive from text if backfill not yet applied
            if not chunk_specials:
                from rag.retrieve.special_tokens import extract_special_tokens

                chunk_specials = extract_special_tokens(
                    f"{payload.get('title') or ''}\n{payload.get('text') or ''}"
                )
            ov = score_token_overlap(query_specials, chunk_specials)
            if ov <= 0:
                continue
            scored.append(_hit_dict(pt.id, ov, payload))
        fetched += len(points)
        if offset is None:
            break

    scored.sort(
        key=lambda h: (-float(h.get("score") or 0.0), str(h.get("chunk_id") or ""))
    )
    return scored[:k]


def collection_point_count(
    client: QdrantClient | None = None,
    collection: str | None = None,
    *,
    doc_id: str | None = None,
    chunk_strategy_id: str | None = None,
    embed_model: str | None = None,
) -> int:
    """Count points, optionally scoped by payload filters (doc / strategy / embed).

    Unfiltered: uses collection ``points_count``. With filters: ``count`` API so a
    non-empty collection that lacks this doc/strategy cannot pass readiness.
    """
    settings = get_settings()
    client = client or get_qdrant_client()
    collection = collection or settings.qdrant_collection
    qfilter = build_filter(
        doc_id=doc_id,
        chunk_strategy_id=chunk_strategy_id,
        embed_model=embed_model,
    )
    if qfilter is None:
        info = client.get_collection(collection)
        return int(info.points_count or 0)
    result = client.count(collection_name=collection, count_filter=qfilter, exact=True)
    return int(result.count or 0)
