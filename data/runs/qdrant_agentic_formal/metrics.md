# Qdrant docs formal @k

**doc_id:** `url:qdrant-docs`  
**strategy:** `agentic_v1_c1000_o0_std` (380 locked chunks; integrity OK)  
**gate:** approved gold 12/12  
**run_id:** `20261128T155059Z_url_qdrant-docs_agentic_v1_c1000_o0_std`

## Classic @k

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.625 | 0.222 | 0.556 |
| 5 | 0.625 | 0.133 | 0.556 |
| 10 | 0.917 | 0.100 | 0.584 |

## RAGAS (secondary)

- context_recall=0.917
- context_precision=0.662
- faithfulness=0.976
- answer_relevancy=0.902
- n_scored=12 / n_errors=6 (judge=gpt-4.1-mini)

## Notes

Live agentic split (`llm_ok=121`, `llm_fallback=0`); coverage carves for `qdr_q01`/`qdr_q09` then minimal rematch. Indexed via `--from-lock`. Compare within-doc; coverage-heavier gold can depress R@k vs Attention.
