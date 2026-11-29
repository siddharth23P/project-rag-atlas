# Scaling Laws formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2001.08361`
- run_id: `20261129T025229Z_arxiv_2001.08361_agentic_v1_c1000_o0_std`
- n_questions: 14 (approved-only)
- collection_points: 128
- lock_chunks: 128
- note: locked agentic remap; 3 coverage carves; formal @k via --from-lock --batch

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.464 | 0.167 | 0.464 |
| 5 | 0.607 | 0.129 | 0.500 |
| 10 | 0.750 | 0.079 | 0.515 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.868
- faithfulness: 1.000
- answer_relevancy: 0.767
- judge: gpt-4.1-mini (n_scored=14, n_errors=7)
