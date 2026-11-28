# ReAct formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2210.03629`
- run_id: `20261128T142630Z_arxiv_2210.03629_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 129
- note: from-lock index; one coverage carve for contribution/few-shot spans

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.700 | 0.244 | 0.611 |
| 5 | 0.800 | 0.173 | 0.628 |
| 10 | 0.867 | 0.093 | 0.635 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.761
- faithfulness: 1.000
- answer_relevancy: 0.839
- judge: gpt-4.1-mini (n_scored=15, n_errors=8)
