# Linux man7+kernel formal @k (agentic_v1_c1000_o0_std)

- doc_id: `url:linux-man7-kernel`
- run_id: `20261129T042448Z_url_linux-man7-kernel_agentic_v1_c1000_o0_std`
- n_questions: 14 (approved-only)
- collection_points: 382
- note: `--from-lock --batch` index + `--batch` eval on shared Qdrant

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.893 | 0.310 | 0.738 |
| 5 | 1.000 | 0.214 | 0.756 |
| 10 | 1.000 | 0.107 | 0.756 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.700
- faithfulness: 1.000
- answer_relevancy: 0.869
- judge: gpt-4.1-mini (n_scored=14, n_errors=7)
