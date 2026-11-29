# InstructGPT formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2203.02155`
- run_id: `20261129T025311Z_arxiv_2203.02155_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 250 (0 coverage carves after agentic split; llm_ok=45, llm_fallback=0)
- note: `--from-lock --batch` index + `--batch` eval; no coverage carves after minimal rematch

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.767 | 0.267 | 0.667 |
| 5 | 0.800 | 0.173 | 0.667 |
| 10 | 0.867 | 0.093 | 0.674 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.798
- faithfulness: 0.976
- answer_relevancy: 0.840
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
