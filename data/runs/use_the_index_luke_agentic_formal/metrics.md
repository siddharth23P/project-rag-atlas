# Use The Index, Luke formal @k (agentic_v1_c1000_o0_std)

- doc_id: `url:use-the-index-luke`
- run_id: `20261129T025104Z_url_use-the-index-luke_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 199
- note: live-path seed remaps for 404 stubs; `--from-lock --batch` index + `--batch` eval

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.933 | 0.333 | 0.900 |
| 5 | 0.933 | 0.200 | 0.900 |
| 10 | 1.000 | 0.107 | 0.908 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.781
- faithfulness: 0.972
- answer_relevancy: 0.920
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
