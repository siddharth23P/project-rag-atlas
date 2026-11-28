# Universal Adversarial Attacks formal @k

**doc_id:** `arxiv:2307.15043`  
**title:** Universal and Transferable Adversarial Attacks on Aligned Language Models  
**strategy:** `agentic_v1_c1000_o0_std` (114 locked chunks; integrity OK)  
**gate:** approved gold 15/15  
**run_id:** `20261128T193017Z_arxiv_2307.15043_agentic_v1_c1000_o0_std`  
**path:** Batch embeds + Batch answer gen (`OPENAI_USE_BATCH=1` / `--batch`)

## Classic @k

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.633 | 0.222 | 0.544 |
| 5 | 0.633 | 0.133 | 0.544 |
| 10 | 0.833 | 0.087 | 0.575 |

## RAGAS (secondary)

- context_recall=1.000
- context_precision=0.765
- faithfulness=0.983
- answer_relevancy=0.712
- n_scored=15 / n_errors=8 (judge=gpt-4.1-mini)

## Notes

Live agentic split (`llm_ok=23`, `llm_fallback=0`); 4 coverage carves for omitted gold spans; indexed via `--from-lock --batch`. Compare within-doc; coverage-heavier gold can depress R@k vs Attention.
