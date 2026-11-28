# vLLM docs formal @k

**doc_id:** `url:vllm-docs`  
**strategy:** `agentic_v1_c1000_o0_std` (572 locked chunks; integrity OK)  
**gate:** approved gold 15/15  
**run_id:** `20261128T164506Z_url_vllm-docs_agentic_v1_c1000_o0_std`  
**path:** Batch embeds + Batch answer gen (`OPENAI_USE_BATCH=1` / `--batch`)

## Classic @k

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.933 | 0.356 | 0.644 |
| 5 | 0.933 | 0.213 | 0.644 |
| 10 | 1.000 | 0.113 | 0.653 |

## RAGAS (secondary)

- context_recall=1.000
- context_precision=0.517
- faithfulness=1.000
- answer_relevancy=0.851
- n_scored=15 / n_errors=7 (judge=gpt-4.1-mini)

## Notes

Live agentic split (`llm_ok=135`, `llm_fallback=1`); indexed via `--from-lock --batch`. Compare within-doc; coverage-heavier gold can depress R@k vs Attention.
