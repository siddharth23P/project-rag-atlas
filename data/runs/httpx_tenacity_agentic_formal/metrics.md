# httpx + tenacity formal @k (agentic_v1_c1000_o0_std)

- doc_id: `url:httpx-tenacity`
- run_id: `20261128T175047Z_url_httpx-tenacity_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 179
- note: natural-chunk rematch only (no coverage carve); `--from-lock --batch` index + `--batch` eval
- seeds: PyPI JSON + GitHub README/docs (10 pages)

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.400 | 0.133 | 0.356 |
| 5 | 0.600 | 0.120 | 0.402 |
| 10 | 0.800 | 0.080 | 0.430 |

## RAGAS (secondary)

- context_recall: 0.967
- context_precision: 0.485
- faithfulness: 0.863
- answer_relevancy: 0.846
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
