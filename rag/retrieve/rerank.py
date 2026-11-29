"""Local cross-encoder rerank (optional sentence-transformers dependency)."""

from __future__ import annotations

from typing import Any, Protocol

_MODEL_CACHE: dict[str, Any] = {}


class RerankError(RuntimeError):
    """Raised when rerank is requested but the local CE stack is unavailable."""


class CrossEncoderLike(Protocol):
    def predict(self, pairs: list[tuple[str, str]]) -> Any: ...


def _load_cross_encoder(model_name: str) -> CrossEncoderLike:
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:  # pragma: no cover - exercised via monkeypatch in tests
        raise RerankError(
            "Local cross-encoder rerank requires the optional extra "
            "`pip install 'project-rag-atlas[rerank]'` (sentence-transformers). "
            "Or set RETRIEVE_RERANK=0 / --no-rerank."
        ) from exc
    model = CrossEncoder(model_name)
    _MODEL_CACHE[model_name] = model
    return model


def passage_text(hit: dict[str, Any], *, use_chunk_context: bool = False) -> str:
    payload = hit.get("payload") or {}
    text = payload.get("text") or hit.get("text_preview") or ""
    text = str(text)
    if use_chunk_context:
        ctx = str(payload.get("chunk_context") or "").strip()
        if ctx:
            return f"{ctx}\n\n{text}"
    return text


def rerank_hits(
    query: str,
    hits: list[dict[str, Any]],
    *,
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    top_k: int | None = None,
    model: CrossEncoderLike | None = None,
    use_chunk_context: bool = False,
) -> list[dict[str, Any]]:
    """Score (query, passage) pairs; return hits sorted by CE score descending."""
    if not hits:
        return []
    ce = model or _load_cross_encoder(model_name)
    pairs = [
        (query, passage_text(h, use_chunk_context=use_chunk_context)) for h in hits
    ]
    raw = ce.predict(pairs)
    scores = [float(s) for s in list(raw)]
    ranked = sorted(
        zip(hits, scores, strict=True),
        key=lambda pair: (-pair[1], str(pair[0].get("chunk_id") or "")),
    )
    out: list[dict[str, Any]] = []
    for hit, score in ranked:
        row = dict(hit)
        row["score"] = score
        row["rerank_model"] = model_name
        out.append(row)
    if top_k is not None:
        return out[: max(0, top_k)]
    return out
