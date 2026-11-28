"""OpenAI embeddings for Phase 1 (text-embedding-3-small). Never fakes vectors."""

from __future__ import annotations

import os

from rag.config import get_settings

# Canonical name only — never alias OPEN_AI_KEY into the embed path.
CANONICAL_OPENAI_KEY_ENV = "OPENAI_API_KEY"
# Common misnomers we diagnose (presence only; values never read into Settings).
_DIAGNOSE_KEY_ENVS = ("OPENAI_API_KEY", "OPEN_AI_KEY")


class MissingOpenAIKeyError(RuntimeError):
    """Raised when OPENAI_API_KEY is required but absent."""


def _env_presence(name: str) -> str:
    """Return presence label for an env var; never includes the value."""
    if name not in os.environ:
        return "absent"
    if not str(os.environ.get(name, "")).strip():
        return "present_but_empty"
    return "present_nonempty"


def openai_key_env_report() -> dict[str, str]:
    """Which candidate secret names are set (no values).

    Also notes whether `.env` declares OPENAI_API_KEY (empty vs nonempty),
    so an empty template line is not mistaken for a Cloud-injected secret.
    """
    report = {name: _env_presence(name) for name in _DIAGNOSE_KEY_ENVS}
    env_path = os.path.join(os.getcwd(), ".env")
    if os.path.isfile(env_path):
        try:
            for line in open(env_path, encoding="utf-8"):
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                if k.strip() != CANONICAL_OPENAI_KEY_ENV:
                    continue
                report["dotenv_OPENAI_API_KEY"] = (
                    "empty" if not v.strip() else "nonempty"
                )
                break
            else:
                report["dotenv_OPENAI_API_KEY"] = "not_declared"
        except OSError:
            report["dotenv_OPENAI_API_KEY"] = "unreadable"
    else:
        report["dotenv_OPENAI_API_KEY"] = "no_dotenv_file"
    return report


def require_openai_api_key() -> str:
    """Read only OPENAI_API_KEY (via Settings). Never falls back to OPEN_AI_KEY."""
    settings = get_settings()
    key = (settings.openai_api_key or "").strip()
    if not key:
        report = openai_key_env_report()
        # Settings may also see an empty .env entry for OPENAI_API_KEY.
        settings_state = "empty_or_unset"
        detail = ", ".join(f"{k}={v}" for k, v in report.items())
        hint = ""
        if report.get("OPEN_AI_KEY") == "present_nonempty" and report.get(
            "OPENAI_API_KEY"
        ) != "present_nonempty":
            hint = (
                " Found nonempty OPEN_AI_KEY — rename the Cloud Agent secret to "
                "OPENAI_API_KEY (code does not alias the misnamed key)."
            )
        raise MissingOpenAIKeyError(
            f"{CANONICAL_OPENAI_KEY_ENV} is missing (settings={settings_state}; "
            f"env: {detail}). Chunk/index path is implemented but embedding + "
            f"Qdrant upsert cannot run without a real OpenAI key "
            f"(vectors are never faked).{hint}"
        )
    return key


def embed_texts(
    texts: list[str],
    *,
    model: str | None = None,
    use_batch: bool | None = None,
) -> list[list[float]]:
    """Embed a batch of texts. Raises MissingOpenAIKeyError if key absent.

    When ``OPENAI_USE_BATCH=1`` (or ``use_batch=True``) and ``len(texts)`` meets
    ``OPENAI_BATCH_MIN_ITEMS``, uses the OpenAI Batch API (~50% cheaper, ≤24h).
    Single-query retrieve / interactive smoke stay on the sync path.
    """
    api_key = require_openai_api_key()
    settings = get_settings()
    model_name = model or settings.openai_embedding_model

    from rag.openai_batch import embed_texts_batch, should_use_batch

    if should_use_batch(len(texts), override=use_batch):
        return embed_texts_batch(texts, model=model_name, api_key=api_key)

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
    # Always sync — interactive retrieve must not wait on a Batch job.
    vectors = embed_texts([query], model=model, use_batch=False)
    return vectors[0]
