"""Generate grounded answers from retrieved contexts for RAGAS gen metrics.

Faithfulness / answer relevancy need a model ``response``. Keep generation
simple and context-bound so scores reflect retrieval + grounded answering.

Message layout puts a stable system (+ optional protocol) prefix first so
OpenAI prompt-prefix caching can hit across formal @k / Wave E eval runs.
Bulk generation uses the Batch API when ``OPENAI_USE_BATCH=1``.
"""

from __future__ import annotations

from openai import OpenAI

from rag.openai_cache import cacheable_chat_messages

SYSTEM = (
    "You answer questions about a research paper using ONLY the provided "
    "context excerpts. Be concise and factual. If the context does not "
    "contain enough information, say you cannot answer from the retrieved "
    "context. Do not invent citations or facts outside the context."
)

DEFAULT_MAX_CONTEXT_CHARS = 12_000
_CONTEXT_SEP = "\n\n---\n\n"


def prepare_generation_contexts(
    contexts: list[str],
    *,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> list[str]:
    """Return contexts truncated to the same payload used for generation.

    When the joined prompt would exceed ``max_context_chars``, collapse to a
    single truncated blob (with a ``[context truncated]`` marker) so
    Faithfulness judges the same text the chat model saw.
    """
    cleaned = [c.strip() for c in contexts if c and c.strip()]
    if not cleaned:
        return []
    joined = _CONTEXT_SEP.join(cleaned)
    if len(joined) <= max_context_chars:
        return cleaned
    return [joined[:max_context_chars] + "\n\n[context truncated]"]


def _user_content(question: str, prepared: list[str]) -> str:
    joined = _CONTEXT_SEP.join(prepared)
    return f"Context excerpts:\n{joined}\n\nQuestion: {question}\n\nAnswer:"


def build_generate_messages(
    question: str,
    contexts: list[str],
    *,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    enable_cache: bool | None = None,
) -> list[dict] | None:
    """Return chat messages for one grounded answer, or None if unanswerable."""
    if not question.strip():
        return None
    prepared = prepare_generation_contexts(contexts, max_context_chars=max_context_chars)
    if not prepared:
        return None
    return cacheable_chat_messages(
        system=SYSTEM,
        user=_user_content(question, prepared),
        enable_cache=enable_cache,
    )


def generate_answer_from_contexts(
    question: str,
    contexts: list[str],
    *,
    api_key: str,
    model: str,
    client: OpenAI | None = None,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    enable_cache: bool | None = None,
) -> str:
    """Return a short answer grounded in ``contexts`` (empty string on failure).

    Truncation matches ``prepare_generation_contexts`` so callers can reuse
    the prepared list for RAGAS Faithfulness. Pass ``client`` to reuse one
    OpenAI instance across questions. Sync path only — use
    ``generate_answers_batch`` for bulk Batch API runs.
    """
    messages = build_generate_messages(
        question,
        contexts,
        max_context_chars=max_context_chars,
        enable_cache=enable_cache,
    )
    if messages is None:
        return ""

    openai_client = client or OpenAI(api_key=api_key)
    resp = openai_client.chat.completions.create(
        model=model,
        temperature=0,
        messages=messages,
    )
    content = (resp.choices[0].message.content or "").strip()
    return content


def generate_answers_batch(
    items: list[dict],
    *,
    api_key: str,
    model: str,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    enable_cache: bool | None = None,
    use_batch: bool | None = None,
    client: OpenAI | None = None,
) -> dict[str, str]:
    """Generate grounded answers for many questions.

    Each item: ``custom_id``, ``question``, ``contexts`` (list[str]).
    Uses Batch API when enabled and enough items; otherwise sync with a
    shared client (still cache-friendly message layout).
    """
    from rag.openai_batch import chat_completions_batch, should_use_batch

    prepared: list[tuple[str, list[dict]]] = []
    for item in items:
        cid = str(item["custom_id"])
        messages = build_generate_messages(
            str(item.get("question") or ""),
            list(item.get("contexts") or []),
            max_context_chars=max_context_chars,
            enable_cache=enable_cache,
        )
        if messages is None:
            continue
        prepared.append((cid, messages))

    if not prepared:
        return {str(i["custom_id"]): "" for i in items}

    if should_use_batch(len(prepared), override=use_batch):
        requests = [
            {
                "custom_id": cid,
                "body": {
                    "model": model,
                    "temperature": 0,
                    "messages": messages,
                },
            }
            for cid, messages in prepared
        ]
        out = chat_completions_batch(requests, api_key=api_key)
        # Fill empties for skipped / failed-to-prepare ids.
        return {str(i["custom_id"]): out.get(str(i["custom_id"]), "") for i in items}

    openai_client = client or OpenAI(api_key=api_key)
    out: dict[str, str] = {}
    for cid, messages in prepared:
        resp = openai_client.chat.completions.create(
            model=model,
            temperature=0,
            messages=messages,
        )
        out[cid] = (resp.choices[0].message.content or "").strip()
    return {str(i["custom_id"]): out.get(str(i["custom_id"]), "") for i in items}
