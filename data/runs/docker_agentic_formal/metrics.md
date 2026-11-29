# Docker Engine+Compose docs formal @k (agentic_v1_c1000_o0_std)

- doc_id: `url:docker-docs`
- run_id: `20261129T020843Z_url_docker-docs_agentic_v1_c1000_o0_std`
- n_questions: 14 (approved-only)
- collection_points: 327
- note: natural-chunk rematch + coverage carve; `--from-lock --batch` index + `--batch` eval

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.571 | 0.190 | 0.429 |
| 5 | 0.857 | 0.171 | 0.496 |
| 10 | 0.964 | 0.100 | 0.514 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.850
- faithfulness: 1.000
- answer_relevancy: 0.877
- judge: gpt-4.1-mini (n_scored=14, n_errors=7)
