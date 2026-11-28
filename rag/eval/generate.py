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


def generate_answer_from_contexts(
    question: str,
    contexts: list[str],
    *,
    api_key: str,
    model: str,
    max_context_chars: int = 12_000,
) -> str:
    """Return a short answer grounded in ``contexts`` (empty string on failure)."""
    if not question.strip():
        return ""
    joined = "\n\n---\n\n".join(c.strip() for c in contexts if c and c.strip())
    if not joined:
        return ""
    if len(joined) > max_context_chars:
        joined = joined[:max_context_chars] + "\n\n[context truncated]"

    client = OpenAI(api_key=api_key)
    resp = client.chat.completions.create(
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
