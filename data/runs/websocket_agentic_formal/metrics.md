# WebSocket RFC+MDN+nginx docs formal @k (agentic_v1_c1000_o0_std)

- doc_id: `url:websocket-docs`
- run_id: `20261129T042724Z_url_websocket-docs_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 346
- note: `--from-lock --batch` index + `--batch` eval on shared `research_chunks_v1` (QDRANT tunnel)

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.433 | 0.156 | 0.467 |
| 5 | 0.700 | 0.147 | 0.530 |
| 10 | 0.767 | 0.080 | 0.540 |

## RAGAS (secondary)

- context_recall: 0.933
- context_precision: 0.720
- faithfulness: 1.000
- answer_relevancy: 0.895
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
