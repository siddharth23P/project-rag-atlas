# Pydantic AI docs formal @k

**doc_id:** `url:pydantic-ai-docs`  
**strategy:** `agentic_v1_c1000_o0_std` (242 locked chunks; integrity OK)  
**gate:** approved gold 15/15  
**run_id:** `20261128T175904Z_url_pydantic-ai-docs_agentic_v1_c1000_o0_std`  
**path:** Batch embeds + Batch answer gen (`OPENAI_USE_BATCH=1` / `--batch`)

## Classic @k

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.733 | 0.267 | 0.600 |
| 5 | 0.833 | 0.187 | 0.630 |
| 10 | 0.933 | 0.107 | 0.640 |

## RAGAS (secondary)

- context_recall=0.967
- context_precision=0.687
- faithfulness=0.983
- answer_relevancy=0.838
- n_scored=15 / n_errors=7 (judge=gpt-4.1-mini)

## Notes

Live agentic split (`llm_ok=60`, `llm_fallback=0`); indexed via `--from-lock --batch`. Primary entry `https://ai.pydantic.dev/` (seeds under `pydantic.dev/docs/ai/`). Compare within-doc.
