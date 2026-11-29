# MemGPT formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2310.08560`
- run_id: `20261129T024856Z_arxiv_2310.08560_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 75
- note: natural-chunk rematch; 0 coverage carves; `--from-lock --batch` index + `--batch` eval

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.767 | 0.267 | 0.689 |
| 5 | 0.800 | 0.173 | 0.689 |
| 10 | 0.867 | 0.093 | 0.696 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.845
- faithfulness: 1.000
- answer_relevancy: 0.847
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
