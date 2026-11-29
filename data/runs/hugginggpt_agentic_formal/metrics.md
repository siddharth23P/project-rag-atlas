# HuggingGPT formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2303.17580`
- run_id: `20261129T025104Z_arxiv_2303.17580_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 139 (2 coverage carves)
- note: `--from-lock --batch` index + `--batch` eval; compare within-doc

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.767 | 0.267 | 0.633 |
| 5 | 0.833 | 0.173 | 0.647 |
| 10 | 0.833 | 0.087 | 0.647 |

## RAGAS (secondary)

- context_recall: 0.933
- context_precision: 0.796
- faithfulness: 0.972
- answer_relevancy: 0.777
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
