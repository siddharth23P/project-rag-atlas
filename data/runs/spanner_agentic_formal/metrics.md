# Spanner formal @k (agentic_v1_c1000_o0_std)

- doc_id: `url:spanner-osdi12`
- run_id: `20261129T052045Z_url_spanner-osdi12_agentic_v1_c1000_o0_std`
- n_questions: 12 (approved-only)
- collection_points: 96
- note: OA PDF; `--from-lock --batch` index + `--batch` eval (shared Qdrant `utah-song-shopping-closes`)

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.625 | 0.222 | 0.514 |
| 5 | 0.625 | 0.133 | 0.514 |
| 10 | 0.917 | 0.100 | 0.549 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.892
- faithfulness: 0.988
- answer_relevancy: 0.782
- judge: gpt-4.1-mini (n_scored=12, n_errors=6)