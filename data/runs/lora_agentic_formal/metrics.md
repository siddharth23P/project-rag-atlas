# LoRA formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2106.09685`
- run_id: `20261128T133330Z_arxiv_2106.09685_agentic_v1_c1000_o0_std`
- n_questions: 14 (approved-only)
- collection_points: 113

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.464 | 0.167 | 0.262 |
| 5 | 0.750 | 0.157 | 0.333 |
| 10 | 0.893 | 0.100 | 0.357 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.794
- faithfulness: 0.951
- answer_relevancy: 0.833
- judge: gpt-4.1-mini (n_scored=14, n_errors=7)
