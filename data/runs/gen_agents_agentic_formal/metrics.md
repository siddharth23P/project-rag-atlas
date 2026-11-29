# Generative Agents formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2304.03442`
- run_id: `20261129T025443Z_arxiv_2304.03442_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 181 (4 coverage carves)
- note: `--from-lock --batch` index + `--batch` eval; compare within-doc

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.400 | 0.133 | 0.322 |
| 5 | 0.467 | 0.093 | 0.336 |
| 10 | 0.500 | 0.053 | 0.345 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.870
- faithfulness: 0.941
- answer_relevancy: 0.805
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
