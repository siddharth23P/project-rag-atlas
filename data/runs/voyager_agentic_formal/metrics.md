# Voyager formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2305.16291`
- run_id: `20261129T025028Z_arxiv_2305.16291_agentic_v1_c1000_o0_std`
- n_questions: 14 (approved-only)
- collection_points: 166 (2 coverage carves after agentic split)
- note: `--from-lock --batch` index + `--batch` eval; Batch 4B agentic systems

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.571 | 0.214 | 0.440 |
| 5 | 0.786 | 0.171 | 0.483 |
| 10 | 0.857 | 0.093 | 0.495 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.751
- faithfulness: 1.000
- answer_relevancy: 0.856
- judge: gpt-4.1-mini (n_scored=14, n_errors=7)
