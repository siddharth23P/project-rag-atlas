# LLM Privacy survey formal @k

**doc_id:** `arxiv:2310.10383`  
**title:** Privacy in Large Language Models: Attacks, Defenses and Future Directions  
**strategy:** `agentic_v1_c1000_o0_std` (248 locked chunks; integrity OK)  
**gate:** approved gold 15/15  
**run_id:** `20261128T193742Z_arxiv_2310.10383_agentic_v1_c1000_o0_std`  
**path:** Batch embeds + Batch answer gen (`OPENAI_USE_BATCH=1` / `--batch`)

## Classic @k

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.833 | 0.289 | 0.800 |
| 5 | 0.833 | 0.173 | 0.800 |
| 10 | 0.933 | 0.100 | 0.810 |

## RAGAS (secondary)

- context_recall=1.000
- context_precision=0.712
- faithfulness=1.000
- answer_relevancy=0.839
- n_scored=15 / n_errors=7 (judge=gpt-4.1-mini)

## Notes

Live agentic split (`llm_ok=43`, `llm_fallback=0`); 1 coverage carve (`priv_q11` MIA); indexed via `--from-lock --batch`. Title confirmed for arXiv `2310.10383` (privacy attacks/defenses survey). Compare within-doc.
