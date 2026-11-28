# Default chunk strategy (Phase 1 Step 5)

**Locked:** `recursive_v1_c1000_o150_std`

| Knob | Value |
|------|-------|
| strategy | `recursive` (LangChain `RecursiveCharacterTextSplitter`) |
| chunk_size | 1000 characters (~250 tokens) |
| overlap | 150 characters (~15%) |
| separators | `\n\n`, `\n`, `. `, ` ` |
| embed model | `text-embedding-3-small` (unchanged across ablation) |

## Ablation (Attention Is All You Need, draft gold, `--allow-draft`)

Same questions, same embed model; gold chunk ids remapped from quote anchors after each re-index.

| strategy_id | chunks | Recall@5 | Precision@5 | MRR | Recall@3 | Recall@10 |
|-------------|-------:|---------:|------------:|----:|---------:|----------:|
| recursive_v1_c2800_o350_std | 23 | 0.929 | 0.257 | 0.625 | 0.607 | 0.929 |
| section_aware_v1_c2800_o350_std | 31 | 0.893 | 0.214 | **0.875** | 0.786 | **1.000** |
| recursive_v1_c1600_o200_std | 36 | 0.893 | **0.271** | 0.770 | 0.667 | 0.929 |
| fixed_v1_c2800_o350_std | 17 | 0.774 | 0.229 | 0.713 | 0.702 | 0.929 |
| **recursive_v1_c1000_o150_std** | 49 | **0.929** | 0.257 | **0.746** | 0.655 | 0.929 |
| recursive_v1_c2800_o0_std | 23 | 0.929 | 0.243 | 0.649 | 0.750 | 0.929 |
| paragraph_v1_c2800_o0_std | 23 | 0.929 | 0.243 | 0.649 | 0.750 | 0.929 |
| section_aware_v1_c1600_o0_std | 43 | 0.857 | 0.214 | 0.852 | **0.821** | 0.964 |

Primary gate for the lock: **Recall@5**, then MRR, then Precision@5.

Tied R@5=0.929 among several recursive/paragraph packs; **`recursive_v1_c1000_o150_std`** wins the gate on higher MRR (0.746) vs the old Step 4 baseline (0.625) at the same Recall@5 / Precision@5.

## Why this default

- Matches best **Recall@5** while improving **MRR** over `c2800/o350`.
- Aligns with common literature size (~256 tokens) without switching embed models.
- Fixed windows lose clearly (R@5 0.774); section-aware still leads MRR/R@10 but trades away R@5 — revisit after human gold approval if first-hit ranking matters more than coverage at k=5.

## What we considered from the web (and deferred)

| Approach | Verdict for Phase 1 |
|----------|---------------------|
| Recursive character (LangChain default) | **Adopted** — recommended starting point |
| Structure / section packing + section-path prefix | Implemented; strong MRR, slightly lower R@5 here |
| Paragraph packing (blank-line merge) | Implemented; ≈ recursive@2800/0 on this paper |
| Fixed-size windows | Sanity check only; weaker R@5 |
| Size/overlap sweeps (~1k / zero overlap) | Ran; smaller recursive won the gate |
| Semantic / embedding breakpoints | **Deferred** — ACL Findings 2025: cost not consistently justified; confounds embed-at-chunk-time |
| Late chunking (Jina-style) | **Deferred** — needs long-context embedder / different API |
| Parent/child retrieve | **Deferred** — retrieve-time change; after freeze |

## Reproduce

```bash
# Requires OPENAI_API_KEY + Qdrant
python -m scripts.run_chunk_ablation --doc-id arxiv:1706.03762 --allow-draft

# Index with the locked default
python -m scripts.index_doc --doc-id arxiv:1706.03762 \
  --strategy recursive --chunk-size 1000 --overlap 150
```

Artifacts: `data/runs/chunk_ablation_summary.json`, `data/runs/chunk_ablation_table.md`.
