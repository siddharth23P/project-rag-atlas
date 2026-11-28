# StreamingLLM formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2309.17453`
- run_id: `20261128T182034Z_arxiv_2309.17453_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 97 (4 coverage carves after agentic split)
- note: `--from-lock --batch` index + `--batch` eval; coverage-heavier gold vs Attention

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.300 | 0.111 | 0.133 |
| 5 | 0.367 | 0.080 | 0.147 |
| 10 | 0.500 | 0.053 | 0.163 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.766
- faithfulness: 1.000
- answer_relevancy: 0.814
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
