# MapReduce formal @k (agentic_v1_c1000_o0_std)

- doc_id: `url:mapreduce-osdi04`
- run_id: `20261129T052917Z_url_mapreduce-osdi04_agentic_v1_c1000_o0_std`
- n_questions: 12 (approved-only)
- collection_points: 80
- note: OA PDF; `--from-lock --batch` index + `--batch` eval

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.833 | 0.306 | 0.694 |
| 5 | 0.833 | 0.183 | 0.694 |
| 10 | 0.917 | 0.100 | 0.703 |

## RAGAS (secondary)

- context_recall: 0.917
- context_precision: 0.780
- faithfulness: 0.983
- answer_relevancy: 0.847
- judge: gpt-4.1-mini (n_scored=12, n_errors=6)