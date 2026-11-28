# GPT-3 formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2005.14165`
- run_id: `20261128T143213Z_arxiv_2005.14165_agentic_v1_c1000_o0_std`
- n_questions: 14 (approved-only)
- collection_points: 303
- note: locked agentic remap; 0 coverage carves (all quotes hit natural chunks)

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.750 | 0.262 | 0.702 |
| 5 | 0.821 | 0.171 | 0.717 |
| 10 | 0.964 | 0.100 | 0.735 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.745
- faithfulness: 1.000
- answer_relevancy: 0.828
- judge: gpt-4.1-mini (n_scored=14, n_errors=7)
