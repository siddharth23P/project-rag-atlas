# Constitutional AI formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2212.08073`
- run_id: `20261129T024929Z_arxiv_2212.08073_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 176 (6 coverage carves; minimal rematch)
- note: `--from-lock --batch` index + `--batch` eval; compare within-doc

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.667 | 0.222 | 0.500 |
| 5 | 0.733 | 0.147 | 0.513 |
| 10 | 0.900 | 0.093 | 0.547 |

## RAGAS (secondary)

- context_recall: 0.967
- context_precision: 0.835
- faithfulness: 0.929
- answer_relevancy: 0.793
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
