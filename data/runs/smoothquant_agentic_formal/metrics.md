# SmoothQuant formal @k

**doc_id:** `arxiv:2211.10438`  
**title:** SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models  
**strategy:** `agentic_v1_c1000_o0_std` (93 locked chunks; integrity OK)  
**gate:** approved gold 14/14  
**run_id:** `20261128T193703Z_arxiv_2211.10438_agentic_v1_c1000_o0_std`  
**path:** Batch embeds + Batch answer gen (`OPENAI_USE_BATCH=1` / `--batch`)

## Classic @k

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.571 | 0.214 | 0.417 |
| 5 | 0.643 | 0.143 | 0.435 |
| 10 | 0.929 | 0.100 | 0.474 |

## RAGAS (secondary)

- context_recall=1.000
- context_precision=0.828
- faithfulness=1.000
- answer_relevancy=0.898
- n_scored=14 / n_errors=7 (judge=gpt-4.1-mini)

## Notes

Live agentic split (`llm_ok=17`, `llm_fallback=0`); 6 coverage carves (`c0087`–`c0092`) where windows omitted gold spans; indexed via `--from-lock --batch` into shared `research_chunks_v1`. Compare within-doc; coverage-heavier gold can depress R@k/MRR vs Attention.
