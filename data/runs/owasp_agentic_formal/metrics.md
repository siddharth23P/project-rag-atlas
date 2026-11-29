# OWASP Top Ten formal @k

**doc_id:** `url:owasp-top-ten`  
**strategy:** `agentic_v1_c1000_o0_std` (263 locked chunks; integrity OK; 0 coverage carves)  
**gate:** approved gold 15/15  
**run_id:** `20261129T042509Z_url_owasp-top-ten_agentic_v1_c1000_o0_std`

## Classic @k

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.767 | 0.289 | 0.578 |
| 5 | 0.900 | 0.200 | 0.611 |
| 10 | 0.967 | 0.113 | 0.619 |

## RAGAS (secondary)

- context_recall=1.000
- context_precision=0.643
- faithfulness=0.917
- answer_relevancy=0.906
- n_scored=15 / n_errors=7 (judge=gpt-4.1-mini)

## Notes

Live agentic lock (**263** chunks; **0** coverage carves). Indexed via `--from-lock --batch` into shared `research_chunks_v1` (+263 points; collection total after index **14069**). Formal `@k` + RAGAS via `--batch`. Compare within-doc, not 1:1 to Attention.
