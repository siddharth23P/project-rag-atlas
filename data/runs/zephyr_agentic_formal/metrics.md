# Zephyr formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2310.16944`
- run_id: `20261129T025034Z_arxiv_2310.16944_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 63 (4 coverage carves)
- note: `--from-lock --batch` index + `--batch` eval; compare within-doc

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.467 | 0.156 | 0.400 |
| 5 | 0.567 | 0.120 | 0.433 |
| 10 | 0.833 | 0.087 | 0.468 |

## RAGAS (secondary)

- context_recall: 0.967
- context_precision: 0.713
- faithfulness: 0.960
- answer_relevancy: 0.830
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
