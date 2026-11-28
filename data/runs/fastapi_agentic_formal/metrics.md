# FastAPI docs formal @k (agentic_v1_c1000_o0_std)

- doc_id: `url:fastapi-docs`
- run_id: `20261128T160738Z_url_fastapi-docs_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 196
- note: natural-chunk rematch only (no coverage carve); `--from-lock --batch` index + `--batch` eval

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.533 | 0.178 | 0.333 |
| 5 | 0.667 | 0.133 | 0.363 |
| 10 | 0.833 | 0.087 | 0.394 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.573
- faithfulness: 1.000
- answer_relevancy: 0.839
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
