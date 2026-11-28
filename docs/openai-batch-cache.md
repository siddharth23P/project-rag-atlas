# OpenAI Batch API + prompt prefix caching

**BLUF:** Cut Wave E eval/ingest cost with Batch (~50% off) for latency-tolerant bulk work, and stable prompt prefixes so chat models hit automatic prompt caching. Locked strategy stays `agentic_v1_c1000_o0_std`. Interactive smoke stays sync.

## When to use which path

| Workload | Path | Why |
|----------|------|-----|
| Formal @k gold answers (`run_eval`) | **Batch** + cache-friendly prompts | Many chat calls; ≤24h OK |
| Multi-doc `--from-lock` indexing | **Batch** embeds | Dozens–hundreds of vectors; wait OK |
| RAGAS secondary (after answers) | Sync judge today (ragas SDK) | Library owns the LLM loop; answers above still Batch |
| Interactive smoke (`smoke_step0/2`, `retrieve`) | **Sync always** | Must be interactive |
| Single query embed | **Sync always** (`embed_query`) | Never waits on a batch job |

Batch 3 formal @k workers should prefer `--batch` / `OPENAI_USE_BATCH=1` once this lands.

## Enable

```bash
# .env (or Cloud Agent secrets / env)
OPENAI_USE_BATCH=1
OPENAI_BATCH_MIN_ITEMS=8          # below this → sync even if batch on
OPENAI_BATCH_POLL_SECONDS=5
OPENAI_BATCH_TIMEOUT_SECONDS=86400
OPENAI_BATCH_COMPLETION_WINDOW=24h
OPENAI_PROMPT_CACHE=1             # default on — stable system/protocol prefix
```

CLI (overrides env for that run when passed):

```bash
# Formal @k: upsert lock + eval with Batch embeds/answers
python -m scripts.index_doc --doc-id arxiv:1706.03762 --from-lock --batch
python -m scripts.run_eval --doc-id arxiv:1706.03762 --batch

# Smoke / debug — omit --batch (and leave OPENAI_USE_BATCH unset)
python -m scripts.smoke_step2
```

## Cost notes

- **Batch API:** ~50% discount vs sync on eligible embed + chat/completions; separate queued-token limits; completion within 24h (often faster).
- **Prompt caching:** automatic on supported chat models when the *rendered prefix* matches. Cached input tokens are billed at the model’s reduced cached-input rate (often ~50%+ off those tokens). Requires enough shared prefix (typically **≥1024 tokens**). Our eval generate path prepends a stable protocol that is **tiktoken-padded to clear that floor** (`SYSTEM` + protocol ≥ 1024; asserted in `tests/test_openai_cache.py`) so Wave E runs can actually hit the cache — not just look cache-shaped.
- **Stacking:** Batch discount and prompt-cache savings are complementary on the sync path; Batch already discounts the full request. Prefer Batch for bulk; keep cache-friendly message order either way.
- **Do not** enable Batch for smoke — you will wait up to the poll timeout for a tiny job.

## Fallback to sync

Fall back (leave `OPENAI_USE_BATCH` unset / `0`, omit `--batch`) when:

1. Interactive smoke or a single retrieve query
2. Debugging a single failing question
3. Batch job times out / expires (raise timeout or retry sync)
4. Item count < `OPENAI_BATCH_MIN_ITEMS` (automatic)
5. You need results in seconds, not minutes/hours

`embed_query` and smoke scripts never opt into Batch.

## Implementation map

| Module | Role |
|--------|------|
| `rag/openai_batch.py` | Submit JSONL → poll → parse Batch results |
| `rag/openai_cache.py` | Stable system + protocol → variable user content |
| `rag/ingest/embed.py` | `embed_texts(..., use_batch=)` |
| `rag/eval/generate.py` | Cacheable messages + `generate_answers_batch` |
| `rag/eval/harness.py` / `scripts/run_eval.py` | `--batch` for formal @k answers |
| `rag/ingest/index_pipeline.py` / `scripts/index_doc.py` | `--batch` for bulk embeds |

## Prompt layout (caching)

```
system: short task rules (stable)
system: shared eval protocol + deterministic pad → ≥1024 tokens with system
user:   Context excerpts: … / Question: … / Answer:   ← only this varies
```

`OPENAI_PROMPT_CACHE=1` (default) is safe now that the prefix meets the floor. Set `0` to drop the protocol block (minimal prompts for debugging / token-saving when you do not need cache hits).
