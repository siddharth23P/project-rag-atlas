# Default chunk strategy (Phase 1 Step 5)

**Locked:** `recursive_v1_c2800_o350_std`

| Knob | Value |
|------|-------|
| strategy | `recursive` (LangChain `RecursiveCharacterTextSplitter`) |
| chunk_size | 2800 characters |
| overlap | 350 characters (~12.5%) |
| separators | `\n\n`, `\n`, `. `, ` ` |
| embed model | `text-embedding-3-small` (unchanged across ablation) |

## Ablation (Attention Is All You Need, draft gold, `--allow-draft`)

Same questions, same embed model; gold chunk ids remapped from quote anchors after each re-index.

| strategy_id | chunks | Recall@5 | Precision@5 | MRR | Recall@3 | Recall@10 |
|-------------|-------:|---------:|------------:|----:|---------:|----------:|
| **recursive_v1_c2800_o350_std** | 23 | **0.929** | 0.257 | 0.625 | 0.607 | 0.929 |
| section_aware_v1_c2800_o350_std | 31 | 0.893 | 0.214 | **0.875** | **0.786** | **1.000** |
| recursive_v1_c1600_o200_std | 36 | 0.893 | **0.271** | 0.770 | 0.667 | 0.929 |

Primary gate for the lock: **Recall@5**, then MRR, then Precision@5.

## Why this default

- Best **Recall@5** on the draft Attention gold set (matches Step 4 smoke ≈0.929).
- Keeps the provisional gold `chunk_ids` aligned without forcing a remapped eval file for multi-doc Wave E.
- Section-aware is a strong runner-up (higher MRR / R@3 / R@10) — revisit after human gold approval if ranking quality matters more than coverage at k=5.

## Reproduce

```bash
# Requires OPENAI_API_KEY + Qdrant
python -m scripts.run_chunk_ablation --doc-id arxiv:1706.03762 --allow-draft

# Index with the locked default
python -m scripts.index_doc --doc-id arxiv:1706.03762 \
  --strategy recursive --chunk-size 2800 --overlap 350
```

Artifacts: `data/runs/chunk_ablation_summary.json`, `data/runs/chunk_ablation_table.md`.
