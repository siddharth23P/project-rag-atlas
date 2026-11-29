# Dynamo formal @k (agentic_v1_c1000_o0_std)

- doc_id: `url:dynamo-sosp07`
- run_id: `20261129T042738Z_url_dynamo-sosp07_agentic_v1_c1000_o0_std`
- n_questions: 12 (approved-only)
- collection_points: 125
- note: OA PDF; `--from-lock --batch` index + `--batch` eval

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.375 | 0.139 | 0.208 |
| 5 | 0.458 | 0.100 | 0.225 |
| 10 | 0.500 | 0.058 | 0.225 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.734
- faithfulness: 0.893
- answer_relevancy: 0.688
- judge: gpt-4.1-mini (n_scored=12, n_errors=6)
