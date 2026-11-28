# Speculative Decoding formal @k

**doc_id:** `arxiv:2211.17192`  
**title:** Fast Inference from Transformers via Speculative Decoding  
**strategy:** `agentic_v1_c1000_o0_std` (67 locked chunks; integrity OK)  
**gate:** approved gold 15/15  
**run_id:** `20261128T181925Z_arxiv_2211.17192_agentic_v1_c1000_o0_std`  
**path:** Batch embeds + Batch answer gen (`OPENAI_USE_BATCH=1` / `--batch`)

## Classic @k

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.567 | 0.200 | 0.422 |
| 5 | 0.767 | 0.160 | 0.469 |
| 10 | 0.933 | 0.100 | 0.488 |

## RAGAS (secondary)

- context_recall=1.000
- context_precision=0.783
- faithfulness=1.000
- answer_relevancy=0.815
- n_scored=15 / n_errors=8 (judge=gpt-4.1-mini)

## Notes

Live agentic split (`llm_ok=11`, `llm_fallback=0`); coverage carves for omitted gold spans; indexed via `--from-lock --batch`. Compare within-doc; coverage-heavier gold can depress R@k vs Attention.
