# DSPy formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2310.03714`
- run_id: `20261129T025914Z_arxiv_2310.03714_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 138 (7 coverage carves after agentic split)
- note: `--from-lock --batch` index + `--batch` eval; coverage-heavier gold vs Attention

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.567 | 0.200 | 0.411 |
| 5 | 0.633 | 0.133 | 0.424 |
| 10 | 0.633 | 0.067 | 0.424 |

## RAGAS (secondary)

- context_recall: 0.933
- context_precision: 0.677
- faithfulness: 0.993
- answer_relevancy: 0.856
- judge: gpt-4.1-mini (n_scored=15, n_errors=8)
