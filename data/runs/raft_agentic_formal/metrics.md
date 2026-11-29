# Raft formal @k (agentic_v1_c1000_o0_std)

- doc_id: `url:raft-consensus`
- run_id: `20261129T042103Z_url_raft-consensus_agentic_v1_c1000_o0_std`
- n_questions: 12 (approved-only)
- collection_points: 116
- note: OA PDF; `--from-lock --batch` index + `--batch` eval

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.667 | 0.222 | 0.583 |
| 5 | 0.833 | 0.167 | 0.621 |
| 10 | 0.958 | 0.100 | 0.642 |

## RAGAS (secondary)

- context_recall: 0.958
- context_precision: 0.808
- faithfulness: 0.976
- answer_relevancy: 0.850
- judge: gpt-4.1-mini (n_scored=12, n_errors=6)
