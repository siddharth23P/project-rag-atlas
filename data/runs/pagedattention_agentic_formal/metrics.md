# vLLM / PagedAttention formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2309.06180`
- run_id: `20261128T195326Z_arxiv_2309.06180_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 128 (6 coverage carves after agentic split)
- note: `--from-lock --batch` index + `--batch` eval; coverage-heavier gold vs Attention; distinct from `url:vllm-docs` formal run

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.567 | 0.200 | 0.422 |
| 5 | 0.567 | 0.120 | 0.422 |
| 10 | 0.767 | 0.080 | 0.447 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.901
- faithfulness: 0.987
- answer_relevancy: 0.850
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
