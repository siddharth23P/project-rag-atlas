# ZeRO formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:1910.02054`
- run_id: `20261129T024924Z_arxiv_1910.02054_agentic_v1_c1000_o0_std`
- n_questions: 14 (approved-only)
- collection_points: 101 (1 coverage carve after agentic split; minimal rematch dropped 1 redundant coverage)
- note: `--from-lock --batch` index + `--batch` eval; Wave E Batch 7C / RFL-96

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.643 | 0.238 | 0.476 |
| 5 | 0.714 | 0.157 | 0.494 |
| 10 | 0.857 | 0.093 | 0.513 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.721
- faithfulness: 1.000
- answer_relevancy: 0.853
- judge: gpt-4.1-mini (n_scored=14, n_errors=7)
