# LangSmith docs formal @k

**doc_id:** `url:langsmith-docs`  
**strategy:** `agentic_v1_c1000_o0_std` (366 locked chunks; integrity OK)  
**gate:** approved gold 15/15  
**run_id:** `20261128T175350Z_url_langsmith-docs_agentic_v1_c1000_o0_std`  
**path:** Batch embeds + Batch answer gen (`OPENAI_USE_BATCH=1` / `--batch`)

## Classic @k

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.767 | 0.267 | 0.700 |
| 5 | 0.767 | 0.160 | 0.700 |
| 10 | 0.867 | 0.093 | 0.710 |

## RAGAS (secondary)

- context_recall=1.000
- context_precision=0.786
- faithfulness=1.000
- answer_relevancy=0.821
- n_scored=15 / n_errors=7 (judge=gpt-4.1-mini)

## Notes

Live agentic split (`llm_ok=136`, `llm_fallback=0`); indexed via `--from-lock --batch`. Compare within-doc; do not require Attention/vLLM R@k.
