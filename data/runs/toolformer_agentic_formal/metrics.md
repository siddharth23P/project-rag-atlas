# Toolformer formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2302.04761`
- run_id: `20261129T025017Z_arxiv_2302.04761_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 117
- note: from-lock index; 9 coverage carves; Batch API

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.233 | 0.089 | 0.233 |
| 5 | 0.433 | 0.093 | 0.273 |
| 10 | 0.567 | 0.060 | 0.290 |

## RAGAS (secondary)

- context_recall: 0.933
- context_precision: 0.615
- faithfulness: 0.933
- answer_relevancy: 0.611
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
