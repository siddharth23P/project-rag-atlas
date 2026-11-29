# AWQ formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2306.00978`
- run_id: `20261129T025310Z_arxiv_2306.00978_agentic_v1_c1000_o0_std`
- n_questions: 14 (approved-only)
- collection_points: 88 (4 coverage carves after agentic split)
- note: `--from-lock --batch` index + `--batch` eval; coverage-heavier gold depresses MRR vs Attention

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.393 | 0.143 | 0.214 |
| 5 | 0.536 | 0.114 | 0.250 |
| 10 | 0.679 | 0.071 | 0.267 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.700
- faithfulness: 1.000
- answer_relevancy: 0.802
- judge: gpt-4.1-mini (n_scored=14, n_errors=7)
