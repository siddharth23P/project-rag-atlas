# FlashAttention formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2205.14135`
- run_id: `20261128T194059Z_arxiv_2205.14135_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 156 (4 coverage carves after agentic split; llm_ok=29, llm_fallback=0)
- note: `--from-lock --batch` index + `--batch` eval; coverage-heavier gold vs Attention

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.633 | 0.222 | 0.467 |
| 5 | 0.633 | 0.133 | 0.467 |
| 10 | 0.833 | 0.087 | 0.491 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.770
- faithfulness: 0.992
- answer_relevancy: 0.849
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
