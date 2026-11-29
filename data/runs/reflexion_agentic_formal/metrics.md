# Reflexion formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2303.11366`
- run_id: `20261129T024709Z_arxiv_2303.11366_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 79 (6 coverage carves; lock 79 chunks)
- note: `--from-lock --batch` index + `--batch` eval; coverage-heavier gold vs Attention

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.800 | 0.289 | 0.733 |
| 5 | 0.933 | 0.200 | 0.767 |
| 10 | 1.000 | 0.107 | 0.776 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.842
- faithfulness: 0.967
- answer_relevancy: 0.829
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
