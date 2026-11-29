"""Runtime settings for Phase 1 (env-backed, no secrets in repo)."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # OpenAI (used from Step 1+)
    openai_api_key: str | None = None
    openai_embedding_model: str = "text-embedding-3-small"
    openai_chat_model: str = "gpt-4.1-mini"
    embedding_dim: int = Field(default=1536, ge=1)

    # Batch API (latency-tolerant bulk embed/chat — formal @k, multi-doc index)
    # Env: OPENAI_USE_BATCH=1. Interactive smoke stays sync (flag off by default).
    openai_use_batch: bool = False
    openai_batch_completion_window: str = "24h"
    openai_batch_poll_seconds: float = Field(default=5.0, ge=0.5)
    openai_batch_timeout_seconds: float = Field(default=86_400.0, ge=60.0)
    openai_batch_min_items: int = Field(default=8, ge=1)

    # Prompt prefix caching: structure chat messages with a stable system/protocol
    # prefix first (automatic OpenAI cache on supported models). Env: OPENAI_PROMPT_CACHE.
    openai_prompt_cache: bool = True

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "research_chunks_v1"

    # Hybrid retrieve (default dense until per-doc gates clear; then flip to hybrid)
    # Env: RETRIEVE_MODE=dense|hybrid, RETRIEVE_RERANK=0|1
    retrieve_mode: str = "dense"
    retrieve_k_dense: int = Field(default=30, ge=1)
    retrieve_k_lex: int = Field(default=30, ge=1)
    retrieve_rrf_k: int = Field(default=60, ge=1)
    retrieve_rerank: bool = False
    retrieve_rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # Lexical scroll safety cap (doc-scoped formal eval is well under this)
    retrieve_lex_scroll_limit: int = Field(default=2000, ge=1)
    # E2: C2 specials-only sparse (sidecar collection — Qdrant 1.13 cannot add
    # sparse vectors to an existing dense-only collection in place).
    # Env: RETRIEVE_SPARSE=0|1, RETRIEVE_C1_LEX=0|1 (payload MatchAny branch)
    retrieve_sparse: bool = False
    retrieve_sparse_name: str = "lexical"
    retrieve_sparse_collection: str = "research_chunks_v1_lexical"
    retrieve_c1_lex: bool = True
    # E3: LLM multi-query rewrite → RRF into CE (query-time; off by default)
    # Env: RETRIEVE_QUERY_REWRITE=0|1, RETRIEVE_QUERY_REWRITE_N=2
    retrieve_query_rewrite: bool = False
    retrieve_query_rewrite_n: int = Field(default=2, ge=0, le=5)
    # E4: prepend payload chunk_context into CE passage (no dense re-embed)
    # Env: RETRIEVE_CE_CHUNK_CONTEXT=0|1
    retrieve_ce_chunk_context: bool = False

    # Langfuse
    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_tracing_enabled: bool = True


@lru_cache
def get_settings() -> Settings:
    return Settings()
