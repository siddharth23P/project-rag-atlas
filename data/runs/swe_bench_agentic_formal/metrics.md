# SWE-bench formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2310.06770`
- run_id: `20261129T052159Z_arxiv_2310.06770_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 210 (1 coverage carve)
- note: `--from-lock --batch` index (skip-if-exists) + `--batch` eval

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.800 | 0.267 | 0.656 |
| 5 | 0.833 | 0.173 | 0.672 |
| 10 | 0.867 | 0.093 | 0.672 |

## RAGAS (secondary)

- context_recall: 0.933
- context_precision: 0.684
- faithfulness: 0.933
- answer_relevancy: 0.884
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
