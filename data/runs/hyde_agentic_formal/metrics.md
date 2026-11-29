# HyDE formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2212.10496`
- run_id: `20261129T024550Z_arxiv_2212.10496_agentic_v1_c1000_o0_std`
- n_questions: 13 (approved-only)
- collection_points: 69 (7 coverage carves after agentic split)
- note: `--from-lock --batch` index + `--batch` eval; coverage-heavier gold vs Attention

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.615 | 0.231 | 0.449 |
| 5 | 0.692 | 0.154 | 0.464 |
| 10 | 0.769 | 0.085 | 0.475 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.787
- faithfulness: 1.000
- answer_relevancy: 0.694
- judge: gpt-4.1-mini (n_scored=13, n_errors=6)
