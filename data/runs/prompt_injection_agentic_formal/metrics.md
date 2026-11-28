# Indirect Prompt Injection formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2302.12173`
- run_id: `20261128T193415Z_arxiv_2302.12173_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 164 (6 coverage carves after agentic split)
- note: `--from-lock --batch` index + `--batch` eval; coverage-heavier gold vs Attention

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.333 | 0.111 | 0.178 |
| 5 | 0.500 | 0.107 | 0.221 |
| 10 | 0.733 | 0.080 | 0.254 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.685
- faithfulness: 0.925
- answer_relevancy: 0.756
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
