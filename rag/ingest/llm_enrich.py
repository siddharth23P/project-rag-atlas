"""Optional OpenAI enrichment for topics / paper_type / related_papers."""

from __future__ import annotations

import json
import urllib.request

from rag.config.topics import TOPICS, normalize_topics
from rag.models.document_meta import DocumentMeta, PaperType, RelatedPaper, RelationType

SYSTEM = (
    "You classify research papers for a RAG corpus. "
    "Return ONLY valid JSON with keys: topics (array of strings from the "
    "allowed vocab), paper_type (one of foundational|survey|method|systems|eval), "
    "related_papers (array of {title, doc_id|null, relation} where relation is "
    "prerequisite|extends|contrasts). Prefer pedagogical prerequisites, not "
    "every citation. Do not invent arXiv doc_ids unless you are sure; use null."
)


def enrich_with_openai(
    meta: DocumentMeta,
    *,
    abstract: str | None,
    api_key: str,
    model: str = "gpt-4.1-mini",
) -> DocumentMeta:
    payload = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "title": meta.title,
                        "abstract": abstract or meta.abstract,
                        "allowed_topics": sorted(TOPICS),
                    }
                ),
            },
        ],
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = body["choices"][0]["message"]["content"]
    draft = json.loads(content)

    topics = normalize_topics(draft.get("topics") or [])
    pt_raw = draft.get("paper_type")
    paper_type = None
    if pt_raw in {e.value for e in PaperType}:
        paper_type = PaperType(pt_raw)

    related: list[RelatedPaper] = []
    for item in draft.get("related_papers") or []:
        if not isinstance(item, dict) or not item.get("title"):
            continue
        rel = item.get("relation")
        if rel not in {e.value for e in RelationType}:
            continue
        related.append(
            RelatedPaper(
                title=str(item["title"]).strip(),
                doc_id=item.get("doc_id"),
                relation=RelationType(rel),
            )
        )

    needs = [f for f in meta.needs_human_edit if f not in ("topics", "paper_type", "related_papers")]
    # Still flag for human review even after LLM draft
    needs.append("llm_draft_review")

    return meta.model_copy(
        update={
            "topics": topics or meta.topics,
            "paper_type": paper_type or meta.paper_type,
            "related_papers": related or meta.related_papers,
            "needs_human_edit": needs,
        }
    )
