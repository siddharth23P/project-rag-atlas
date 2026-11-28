# Default chunk strategy (Phase 1 Step 5)

**Locked:** `agentic_v1_c1000_o0_std`

| Knob | Value |
|------|-------|
| strategy | `agentic` (LLM section-scoped smart chunking via `gpt-4.1-mini`) |
| chunk_size | 1000 characters (hard max per chunk) |
| overlap | 0 (structure/LLM boundaries; no sliding window) |
| embed model | `text-embedding-3-small` (unchanged across ablation) |

Cheap stable alternative (no chat calls at index time): `recursive_v1_c1000_o150_std`.

## How agentic chunking works here

Practical Phase 1 variant of [agentic / LLM smart chunking](https://www.ibm.com/think/topics/agentic-chunking) (Weaviate / proposition-agent literature):

1. Detect paper section headings.
2. For each section (or char-window inside large sections), ask the chat model to return coherent, self-contained chunks under `chunk_size`.
3. Prefix chunks with `[Section: …]` for embedding context.
4. Fall back to recursive split if a call fails (counted as `llm_fallback` in ablation notes).
5. Chunk text must be **verbatim** PDF spans (no lightly cleaned paraphrases) so remap + integrity quote checks stay honest.

**Not** the full per-proposition assignment loop (one LLM call per sentence) — that is too expensive for multi-doc ingest. Full proposition→agent packing remains deferred.

Approved gold for Attention is remapped onto this lock (`data/eval/locks/agentic_v1_c1000_o0_std_arxiv_1706.03762.chunks.json`). Re-stamp with `python -m scripts.remap_agentic_gold` after re-chunking. Live @k re-gate on approved gold needs Qdrant + embeddings — **upsert the lock** (`index_doc --from-lock`), not a fresh agentic LLM split (coverage chunk ids would miss).

## Ablation (Attention Is All You Need, draft gold, `--allow-draft`)

Same questions, same embed model; gold remapped from quote anchors after each re-index.

| strategy_id | chunks | Recall@5 | Precision@5 | MRR | Recall@3 | Recall@10 |
|-------------|-------:|---------:|------------:|----:|---------:|----------:|
| recursive_v1_c2800_o350_std | 23 | 0.929 | 0.257 | 0.625 | 0.607 | 0.929 |
| section_aware_v1_c2800_o350_std | 31 | 0.893 | 0.214 | 0.875 | 0.786 | 1.000 |
| recursive_v1_c1600_o200_std | 36 | 0.893 | 0.271 | 0.770 | 0.667 | 0.929 |
| fixed_v1_c2800_o350_std | 17 | 0.774 | 0.229 | 0.713 | 0.702 | 0.929 |
| recursive_v1_c1000_o150_std | 49 | 0.929 | **0.257** | 0.746 | 0.655 | 0.929 |
| recursive_v1_c2800_o0_std | 23 | 0.929 | 0.243 | 0.649 | 0.750 | 0.929 |
| paragraph_v1_c2800_o0_std | 23 | 0.929 | 0.243 | 0.649 | 0.750 | 0.929 |
| section_aware_v1_c1600_o0_std | 43 | 0.857 | 0.214 | 0.852 | 0.821 | 0.964 |
| **agentic_v1_c1000_o0_std** | ~58 | **0.929** | 0.229 | **0.964** | **0.893** | **1.000** |

Primary gate: **Recall@5**, then MRR, then Precision@5.

## Why this default

- Ties best **Recall@5** (0.929) with the strongest recursive packs.
- Best **MRR** (0.964) and **R@3** (0.893) on the draft gold — first relevant hit lands much earlier.
- Cost tradeoff: chat-model calls at index time (~1–2 min / Attention paper here); re-runs can vary chunk count slightly even at temperature 0.
- For bulk Wave E ingest under a tight budget, prefer `recursive_v1_c1000_o150_std` and keep agentic for high-value papers.

## What we considered (web) and status

| Approach | Status |
|----------|--------|
| Recursive character (LangChain default) | Ran — strong cheap baseline |
| Structure / section packing | Ran — strong MRR, slightly lower R@5 |
| Paragraph packing | Ran — ≈ recursive@2800/0 |
| Fixed-size windows | Ran — weaker R@5 |
| Size/overlap sweeps | Ran |
| **Agentic / LLM smart chunking** | **Ran + locked** (section-scoped) |
| Full proposition→per-sentence agent loop | Deferred (cost) |
| Embedding semantic breakpoints | Deferred (ACL’25 Findings) |
| Late chunking | Deferred (embed-model confound) |
| Parent/child retrieve | Deferred (post-freeze) |

## Reproduce

```bash
# Full expanded grid (includes agentic; slower)
python -m scripts.run_chunk_ablation --doc-id arxiv:1706.03762 --allow-draft

# Formal approved-gold @k: upsert the tracked lock (incl. coverage chunks)
python -m scripts.index_doc --doc-id arxiv:1706.03762 --from-lock
python -m scripts.run_eval --doc-id arxiv:1706.03762

# Live agentic re-chunk (ablation / remap — then re-run remap_agentic_gold)
python -m scripts.index_doc --doc-id arxiv:1706.03762 \
  --strategy agentic --chunk-size 1000 --overlap 0

# Cheap alternative
python -m scripts.index_doc --doc-id arxiv:1706.03762 \
  --strategy recursive --chunk-size 1000 --overlap 150
```

Artifacts: `data/runs/chunk_ablation_summary.json`, `data/runs/chunk_ablation_table.md`.
