# Paxos Made Simple formal @k (agentic_v1_c1000_o0_std)

- doc_id: `url:paxos-simple`
- run_id: `20261129T025534Z_url_paxos-simple_agentic_v1_c1000_o0_std`
- n_questions: 12 (approved-only)
- collection_points: 46
- note: OA PDF (Lamport); `--from-lock --batch` index + `--batch` eval

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.542 | 0.194 | 0.528 |
| 5 | 0.750 | 0.167 | 0.569 |
| 10 | 1.000 | 0.108 | 0.598 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.782
- faithfulness: 0.889
- answer_relevancy: 0.925
- judge: gpt-4.1-mini (n_scored=12, n_errors=6)
