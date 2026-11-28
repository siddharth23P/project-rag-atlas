# Jailbroken formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2307.02483`
- run_id: `20261128T194325Z_arxiv_2307.02483_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 150 (0 coverage carves; natural rematch only)
- note: `--from-lock --batch` index + `--batch` eval; compare within-doc

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.500 | 0.178 | 0.422 |
| 5 | 0.500 | 0.107 | 0.422 |
| 10 | 0.700 | 0.073 | 0.450 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.823
- faithfulness: 1.000
- answer_relevancy: 0.854
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
