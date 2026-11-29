# Chain-of-Thought formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2201.11903`
- run_id: `20261129T042225Z_arxiv_2201.11903_agentic_v1_c1000_o0_std`
- n_questions: 14 (approved-only)
- collection_points: 197 (3 coverage carves after agentic split)
- note: `--from-lock --batch` index + `--batch` eval; coverage-heavier gold vs Attention

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.500 | 0.167 | 0.369 |
| 5 | 0.571 | 0.114 | 0.383 |
| 10 | 0.786 | 0.079 | 0.411 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.843
- faithfulness: 0.988
- answer_relevancy: 0.891
- judge: gpt-4.1-mini (n_scored=14, n_errors=7)
