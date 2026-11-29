# PostgreSQL Documentation formal @k (agentic_v1_c1000_o0_std)

- doc_id: `url:postgresql-docs`
- run_id: `20261129T020901Z_url_postgresql-docs_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 208 (0 coverage carves; agentic llm_ok=46)
- note: `--from-lock --batch` index + `--batch` eval; Wave E Batch 6A URL docs; compare within-doc

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.833 | 0.289 | 0.689 |
| 5 | 0.967 | 0.200 | 0.719 |
| 10 | 0.967 | 0.100 | 0.719 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.767
- faithfulness: 0.976
- answer_relevancy: 0.882
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
