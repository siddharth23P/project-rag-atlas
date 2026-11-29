# MMLU formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2009.03300`
- run_id: `20261129T024219Z_arxiv_2009.03300_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 119
- note: Measuring Massive Multitask Language Understanding; `--from-lock --batch` index + `--batch` eval

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.767 | 0.267 | 0.611 |
| 5 | 0.833 | 0.173 | 0.628 |
| 10 | 0.967 | 0.100 | 0.650 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.762
- faithfulness: 1.000
- answer_relevancy: 0.745
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
