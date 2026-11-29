# Ragas paper formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2309.15217` (distinct from `url:ragas-docs`)
- run_id: `20261129T052057Z_arxiv_2309.15217_agentic_v1_c1000_o0_std`
- n_questions: 13 (approved-only)
- collection_points: 52
- note: `--from-lock --batch` index + `--batch` eval on shared Qdrant

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.346 | 0.128 | 0.295 |
| 5 | 0.692 | 0.154 | 0.360 |
| 10 | 0.923 | 0.100 | 0.390 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.834
- faithfulness: 1.000
- answer_relevancy: 0.777
- judge: gpt-4.1-mini (n_scored=13, n_errors=6)
