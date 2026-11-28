# HF Transformers docs formal @k

**doc_id:** `url:hf-transformers`  
**strategy:** `agentic_v1_c1000_o0_std` (199 locked chunks; integrity OK)  
**gate:** approved gold 13/13  
**run_id:** `20261128T161216Z_url_hf-transformers_agentic_v1_c1000_o0_std`  
**path:** Batch embeds + Batch answers (`--batch` / `OPENAI_USE_BATCH=1`)

## Classic @k

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.962 | 0.333 | 0.833 |
| 5 | 0.962 | 0.200 | 0.833 |
| 10 | 1.000 | 0.108 | 0.833 |

## RAGAS (secondary)

- context_recall=1.000
- context_precision=0.689
- faithfulness=1.000
- answer_relevancy=0.851
- n_scored=13 / n_errors=6 (judge=gpt-4.1-mini)

## Notes

Live agentic split (`llm_ok=63`, `llm_fallback=0`); coverage carves for PEFT quotes then minimal rematch. Indexed + evaluated with `--batch`.
