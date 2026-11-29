# Chinchilla formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2203.15556`
- run_id: `20261129T025426Z_arxiv_2203.15556_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 148 (4 coverage carves after agentic split; llm_ok=22, llm_fallback=0)
- note: `--from-lock --batch` index + `--batch` eval; coverage-heavier gold vs Attention

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.367 | 0.133 | 0.267 |
| 5 | 0.567 | 0.120 | 0.313 |
| 10 | 0.667 | 0.073 | 0.320 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.763
- faithfulness: 1.000
- answer_relevancy: 0.804
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
