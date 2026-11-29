# Google SRE Book formal @k (agentic_v1_c1000_o0_std)

- doc_id: `url:sre-book`
- run_id: `20261129T025455Z_url_sre-book_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 377
- note: natural-chunk rematch (no coverage carve); `--from-lock --batch` index + `--batch` eval

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.967 | 0.333 | 0.844 |
| 5 | 0.967 | 0.200 | 0.844 |
| 10 | 0.967 | 0.100 | 0.844 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.906
- faithfulness: 0.947
- answer_relevancy: 0.872
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
