# Ragas docs formal @k

**doc_id:** `url:ragas-docs`  
**strategy:** `agentic_v1_c1000_o0_std` (132 locked chunks; integrity OK)  
**embed:** `text-embedding-3-small`  
**gate:** approved gold 12/12  
**run_id:** `20261128T154047Z_url_ragas-docs_agentic_v1_c1000_o0_std`

## Classic @k

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.667 | 0.278 | 0.569 |
| 5 | 0.708 | 0.183 | 0.569 |
| 10 | 1.000 | 0.125 | 0.608 |

## RAGAS (secondary)

| metric | mean |
|--------|------|
| context_recall | 0.958 |
| context_precision | 0.631 |
| faithfulness | 0.991 |
| answer_relevancy | 0.885 |

Judge: `gpt-4.1-mini` (n_scored=12, n_errors=6).

Within-doc only — do not compare 1:1 to Attention R@5.
