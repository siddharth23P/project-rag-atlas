# Redis docs formal @k

**doc_id:** `url:redis-docs`  
**strategy:** `agentic_v1_c1000_o0_std` (278 locked chunks; integrity OK; 0 coverage carves)  
**gate:** approved gold 15/15  
**run_id:** `20261129T020904Z_url_redis-docs_agentic_v1_c1000_o0_std`

## Classic @k

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.633 | 0.222 | 0.489 |
| 5 | 0.700 | 0.147 | 0.502 |
| 10 | 0.933 | 0.100 | 0.532 |

## RAGAS (secondary)

- context_recall=1.000
- context_precision=0.657
- faithfulness=0.995
- answer_relevancy=0.842
- n_scored=15 / n_errors=7 (judge=gpt-4.1-mini)

## Notes

Live agentic split (`llm_ok=61`, `llm_fallback=0`); **0 coverage carves**. Indexed via `--from-lock --batch` into shared `research_chunks_v1` (+278 points). Compare within-doc, not 1:1 to Attention.
