# Mamba formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2312.00752`
- run_id: `20261128T142812Z_arxiv_2312.00752_agentic_v1_c1000_o0_std`
- n_questions: 14 (approved-only)
- collection_points: 190
- note: natural-chunk rematch only (no coverage carve); from-lock index

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.750 | 0.262 | 0.512 |
| 5 | 0.893 | 0.186 | 0.544 |
| 10 | 1.000 | 0.107 | 0.552 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.712
- faithfulness: 0.986
- answer_relevancy: 0.868
- judge: gpt-4.1-mini (n_scored=14, n_errors=7)
