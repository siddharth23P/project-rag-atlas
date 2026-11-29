# HELM formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2211.09110`
- run_id: `20261129T042147Z_arxiv_2211.09110_agentic_v1_c1000_o0_std`
- n_questions: 14 (approved-only)
- collection_points: 823
- note: 162p paper; recursive fallback under prior 429; coverage-heavy — compare within-doc; `--from-lock --batch` index + `--batch` eval

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.036 | 0.024 | 0.071 |
| 5 | 0.143 | 0.043 | 0.089 |
| 10 | 0.357 | 0.043 | 0.123 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.721
- faithfulness: 1.000
- answer_relevancy: 0.831
- judge: gpt-4.1-mini (n_scored=14, n_errors=7)
