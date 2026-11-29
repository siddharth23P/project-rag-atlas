# DPO formal @k

**doc_id:** `arxiv:2305.18290`  
**title:** Direct Preference Optimization: Your Language Model is Secretly a Reward Model  
**strategy:** `agentic_v1_c1000_o0_std` (138 locked chunks; integrity OK)  
**gate:** approved gold 15/15  
**run_id:** `20261129T025350Z_arxiv_2305.18290_agentic_v1_c1000_o0_std`  
**path:** Batch embeds + Batch answer gen (`OPENAI_USE_BATCH=1` / `--batch`)

## Classic @k

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.433 | 0.156 | 0.300 |
| 5 | 0.500 | 0.107 | 0.317 |
| 10 | 0.567 | 0.060 | 0.326 |

## RAGAS (secondary)

- context_recall=1.000
- context_precision=0.743
- faithfulness=0.935
- answer_relevancy=0.741
- n_scored=15 / n_errors=7 (judge=gpt-4.1-mini)

## Notes

Live agentic split (`llm_ok=24`, `llm_fallback=1`); 5 coverage carves for omitted gold spans; indexed via `--from-lock --batch` (no `--force`). Compare within-doc; coverage-heavier gold depresses R@k vs Attention.
