# CAP formal @k (agentic_v1_c1000_o0_std)

- doc_id: `url:cap-gilbert-lynch`
- run_id: `20261129T053619Z_url_cap-gilbert-lynch_agentic_v1_c1000_o0_std`
- n_questions: 12 (approved-only)
- collection_points: 59
- note: MIT CSAIL Perspectives PDF; `--from-lock --batch`

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.417 | 0.139 | 0.319 |
| 5 | 0.583 | 0.133 | 0.361 |
| 10 | 0.917 | 0.100 | 0.403 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.807
- faithfulness: 0.975
- answer_relevancy: 0.711
- judge: gpt-4.1-mini (n_scored=12, n_errors=6)