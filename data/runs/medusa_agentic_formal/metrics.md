# Medusa formal @k

**doc_id:** `arxiv:2401.10774`  
**title:** Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads  
**strategy:** `agentic_v1_c1000_o0_std` (127 locked chunks; integrity OK)  
**gate:** approved gold 15/15  
**run_id:** `20261128T193734Z_arxiv_2401.10774_agentic_v1_c1000_o0_std`  
**path:** Batch embeds + Batch answer gen (`OPENAI_USE_BATCH=1` / `--batch`)

## Classic @k

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.333 | 0.133 | 0.144 |
| 5 | 0.500 | 0.120 | 0.191 |
| 10 | 0.633 | 0.073 | 0.204 |

## RAGAS (secondary)

- context_recall=0.933
- context_precision=0.784
- faithfulness=0.978
- answer_relevancy=0.781
- n_scored=15 / n_errors=7 (judge=gpt-4.1-mini)

## Notes

Live agentic split (`llm_ok=20`, `llm_fallback=0`); coverage carves for omitted gold spans; indexed via `--from-lock --batch` (no `--force`). Compare within-doc; coverage-heavier gold depresses R@k vs Attention.
