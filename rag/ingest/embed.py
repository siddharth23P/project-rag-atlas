"""OpenAI embeddings for Phase 1 (text-embedding-3-small). Never fakes vectors."""

from __future__ import annotations

from rag.config import get_settings


class MissingOpenAIKeyError(RuntimeError):
    """Raised when OPENAI_API_KEY is required but absent."""


def require_openai_api_key() -> str:
    settings = get_settings()
    key = (settings.openai_api_key or "").strip()
    if not key:
        raise MissingOpenAIKeyError(
            "OPENAI_API_KEY is missing. Chunk/index path is implemented but "
            "embedding + Qdrant upsert cannot run without a real OpenAI key "
            "(vectors are never faked)."
        )
    return key


def embed_texts(texts: list[str], *, model: str | None = None) -> list[list[float]]:
    """Embed a batch of texts. Raises MissingOpenAIKeyError if key absent."""
    api_key = require_openai_api_key()
    settings = get_settings()
    model_name = model or settings.openai_embedding_model

    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    # OpenAI allows large batches; keep a modest cap for Phase 1 PDFs.
    out: list[list[float]] = []
    batch_size = 64
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = client.embeddings.create(model=model_name, input=batch)
        # API returns data possibly out of order — sort by index.
        ordered = sorted(resp.data, key=lambda d: d.index)
        out.extend([list(d.embedding) for d in ordered])
    if len(out) != len(texts):
        raise RuntimeError(f"embed count mismatch: got {len(out)} for {len(texts)} texts")
    return out


def embed_query(query: str, *, model: str | None = None) -> list[float]:
    vectors = embed_texts([query], model=model)
    return vectors[0]
