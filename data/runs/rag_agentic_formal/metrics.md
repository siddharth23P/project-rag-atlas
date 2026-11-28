# RAG (Lewis et al.) formal @k (`agentic_v1_c1000_o0_std`)

- doc_id: `arxiv:2005.11401`
- run_id: `20261128T142443Z_arxiv_2005.11401_agentic_v1_c1000_o0_std`
- n_questions: 14 (approved-only)
- collection_points: 95 (from-lock, incl. 1 coverage carve for Table 1 NQ score)

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.893 | 0.310 | 0.810 |
| 5 | 0.893 | 0.186 | 0.810 |
| 10 | 0.893 | 0.093 | 0.810 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.788
- faithfulness: 1.000
- answer_relevancy: 0.913
- judge: gpt-4.1-mini (n_scored=14, n_errors=7)
