# Actions + pytest docs formal @k

**doc_id:** `url:actions-pytest`  
**strategy:** `agentic_v1_c1000_o0_std` (409 locked chunks; integrity OK; 0 coverage carves)  
**gate:** approved gold 15/15  
**run_id:** `20261129T042147Z_url_actions-pytest_agentic_v1_c1000_o0_std`

## Classic @k

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.533 | 0.178 | 0.467 |
| 5 | 0.533 | 0.107 | 0.467 |
| 10 | 0.600 | 0.060 | 0.473 |

## RAGAS (secondary)

- context_recall=0.967
- context_precision=0.673
- faithfulness=0.973
- answer_relevancy=0.880
- n_scored=15 / n_errors=7 (judge=gpt-4.1-mini)

## Notes

Live agentic split (`llm_ok=114`, `llm_fallback=61`); **0 coverage carves**. Indexed via `--from-lock --batch` into shared `research_chunks_v1` (+409 points). Compare within-doc, not 1:1 to Attention.
