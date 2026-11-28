"""Generate grounded answers from retrieved contexts for RAGAS gen metrics.

Faithfulness / answer relevancy need a model ``response``. Keep generation
simple and context-bound so scores reflect retrieval + grounded answering.
"""

from __future__ import annotations

from openai import OpenAI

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


def generate_answer_from_contexts(
    question: str,
    contexts: list[str],
    *,
    api_key: str,
    model: str,
    client: OpenAI | None = None,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> str:
    """Return a short answer grounded in ``contexts`` (empty string on failure).

    Truncation matches ``prepare_generation_contexts`` so callers can reuse
    the prepared list for RAGAS Faithfulness. Pass ``client`` to reuse one
    OpenAI instance across questions.
    """
    if not question.strip():
        return ""
    prepared = prepare_generation_contexts(contexts, max_context_chars=max_context_chars)
    if not prepared:
        return ""
    joined = _CONTEXT_SEP.join(prepared)

    openai_client = client or OpenAI(api_key=api_key)
    resp = openai_client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Context excerpts:\n{joined}\n\n"
                    f"Question: {question}\n\nAnswer:"
                ),
            },
        ],
    )
    content = (resp.choices[0].message.content or "").strip()
    return content
