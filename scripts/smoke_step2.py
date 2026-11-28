"""Step 2 smoke: chunk Attention paper → embed → upsert → filtered search.

Prereqs:
  docker compose up -d   # Qdrant + Langfuse (or local Qdrant on :6333)
  cp .env.example .env   # set OPENAI_API_KEY
  pip install -e .

Run:
  python -m scripts.smoke_step2

Without OPENAI_API_KEY: chunking still runs; embed/upsert/search are blocked
(no fake vectors). Exit code 2.
"""

from __future__ import annotations

import json
import sys

from dotenv import load_dotenv

load_dotenv()

from rag.config import get_settings
from rag.ingest.embed import MissingOpenAIKeyError, openai_key_env_report
from rag.ingest.index_pipeline import run_index
from rag.models.chunk import ChunkConfig, ChunkStrategy
from rag.retrieve.qdrant_ops import ensure_collection, get_qdrant_client
from rag.retrieve.search import retrieve

DOC_ID = "arxiv:1706.03762"


def main() -> int:
    settings = get_settings()
    # Cheap path for smoke (locked prod default is agentic — needs chat at split).
    config = ChunkConfig(
        strategy=ChunkStrategy.recursive, chunk_size=1000, overlap=150
    )
    strategy_id = config.strategy_id()
    print(f"Step 2 smoke — doc={DOC_ID} strategy={strategy_id}")
    print(f"Qdrant → {settings.qdrant_url}  collection={settings.qdrant_collection}")
    # Presence only — never print secret values. Code reads OPENAI_API_KEY only.
    print("openai_key_env:", json.dumps(openai_key_env_report()))

    # Collection ensure (works without OpenAI)
    try:
        client = get_qdrant_client()
        status = ensure_collection(client)
        print(f"collection: {status}")
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: Qdrant unreachable: {exc}", file=sys.stderr)
        print(
            "Start local stack: docker compose up -d  (or a Qdrant binary on :6333)",
            file=sys.stderr,
        )
        return 1

    result = run_index(DOC_ID, config=config)
    print(
        json.dumps(
            {
                "chunk_strategy_id": result.chunk_strategy_id,
                "chunk_count": result.chunk_count,
                "points_upserted": result.points_upserted,
                "collection_points": result.collection_points,
                "blocked": result.blocked,
            },
            indent=2,
        )
    )

    if result.blocked:
        print(
            "\n=== SMOKE BLOCKED (expected without OPENAI_API_KEY) ===\n"
            "Implemented: ChunkConfig + recursive split + index/retrieve CLIs + "
            "Langfuse spans.\n"
            "Not run: embed / upsert / filtered search (vectors never faked).\n"
            "Fix: set OPENAI_API_KEY in .env and re-run: python -m scripts.smoke_step2",
            file=sys.stderr,
        )
        # Show a sample chunk so the path is visibly real
        if result.chunks:
            sample = result.chunks[0]
            print(
                json.dumps(
                    {
                        "sample_chunk_id": sample.chunk_id,
                        "ordinal": sample.ordinal,
                        "token_estimate": sample.token_estimate,
                        "text_preview": sample.text[:200],
                    },
                    indent=2,
                )
            )
        return 2

    if result.points_upserted != result.chunk_count:
        print(
            f"ASSERT FAIL: points_upserted ({result.points_upserted}) "
            f"!= chunk_count ({result.chunk_count})",
            file=sys.stderr,
        )
        return 1
    if result.chunk_count <= 0:
        print("ASSERT FAIL: expected chunk_count > 0", file=sys.stderr)
        return 1

    # Filtered search samples — assert hits, scores, filter exclusivity.
    # chunk_id stays {doc_id}::cNNNN; strategy lives in payload + point_id_for kwarg.
    queries = [
        ("What is multi-head attention?", {"doc_id": DOC_ID}),
        ("scaled dot-product attention", {"doc_id": DOC_ID, "topics": ["transformers"]}),
        ("BLEU score English-to-German", {"topics": ["attention"]}),
    ]
    samples = []
    for q, filt in queries:
        try:
            hits = retrieve(q, k=3, chunk_strategy_id=strategy_id, **filt)
        except MissingOpenAIKeyError as exc:
            print(f"BLOCKED mid-search: {exc}", file=sys.stderr)
            return 2
        if not hits:
            print(f"ASSERT FAIL: no hits for query={q!r} filter={filt}", file=sys.stderr)
            return 1
        top = hits[0]
        if top.get("score") is None or float(top["score"]) <= 0:
            print(f"ASSERT FAIL: non-positive top score for {q!r}: {top}", file=sys.stderr)
            return 1
        if "doc_id" in filt and top.get("doc_id") != filt["doc_id"]:
            print(
                f"ASSERT FAIL: doc_id filter leak for {q!r}: got {top.get('doc_id')}",
                file=sys.stderr,
            )
            return 1
        if "topics" in filt:
            hit_topics = set(top.get("topics") or [])
            wanted = set(filt["topics"])
            if hit_topics.isdisjoint(wanted):
                print(
                    f"ASSERT FAIL: topics filter exclusivity for {q!r}: "
                    f"wanted any of {wanted}, got {hit_topics}",
                    file=sys.stderr,
                )
                return 1
        cid = str(top.get("chunk_id") or "")
        # Gold/lock shape: {doc_id}::cNNNN (strategy NOT embedded in chunk_id).
        if "doc_id" in filt or cid.startswith(f"{DOC_ID}::"):
            if not cid.startswith(f"{DOC_ID}::c"):
                print(
                    f"ASSERT FAIL: unexpected chunk_id shape {cid!r} "
                    f"(expected prefix {DOC_ID}::c)",
                    file=sys.stderr,
                )
                return 1
            hit_strategy = top.get("chunk_strategy_id")
            if hit_strategy is None and isinstance(top.get("payload"), dict):
                hit_strategy = top["payload"].get("chunk_strategy_id")
            if hit_strategy != strategy_id:
                print(
                    f"ASSERT FAIL: chunk_strategy_id mismatch for {q!r}: "
                    f"got {hit_strategy!r}, expected {strategy_id!r}",
                    file=sys.stderr,
                )
                return 1
        samples.append(
            {
                "query": q,
                "filter": filt,
                "top": [
                    {
                        "score": h["score"],
                        "chunk_id": h["chunk_id"],
                        "doc_id": h["doc_id"],
                        "topics": h["topics"],
                        "chunk_strategy_id": h.get("chunk_strategy_id"),
                        "text_preview": h["text_preview"],
                    }
                    for h in hits
                ],
            }
        )

    print(json.dumps({"sample_searches": samples}, indent=2))
    print("Step 2 smoke OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
