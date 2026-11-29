# Self-Instruct formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2212.10560`
- run_id: `20261129T025210Z_arxiv_2212.10560_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 134 (9 coverage carves)
- note: `--from-lock --batch` index + `--batch` eval; compare within-doc

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.600 | 0.200 | 0.422 |
| 5 | 0.700 | 0.147 | 0.456 |
| 10 | 0.833 | 0.087 | 0.471 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.832
- faithfulness: 0.967
- answer_relevancy: 0.897
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
