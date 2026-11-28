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

    # Langfuse
    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_tracing_enabled: bool = True


@lru_cache
def get_settings() -> Settings:
    return Settings()
