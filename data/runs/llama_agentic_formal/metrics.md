# LLaMA formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2302.13971`
- run_id: `20261129T024705Z_arxiv_2302.13971_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 123 (7 coverage carves after agentic split)
- note: `--from-lock --batch` index + `--batch` eval; Wave E Batch 4D; compare within-doc

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.600 | 0.200 | 0.411 |
| 5 | 0.700 | 0.147 | 0.444 |
| 10 | 0.767 | 0.080 | 0.456 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.815
- faithfulness: 0.987
- answer_relevancy: 0.791
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
