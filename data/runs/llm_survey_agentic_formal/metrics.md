# LLM Survey formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2303.18223` (Zhao et al., *A Survey of Large Language Models*)
- run_id: `20261129T042306Z_arxiv_2303.18223_agentic_v1_c1000_o0_std`
- n_questions: 15 (approved-only)
- collection_points: 1127 (3 coverage carves; llm_ok=121, llm_fallback=73 incl. mid-run credit 429)
- note: `--from-lock --batch` index + `--batch` eval; Wave E Batch 4D; compare within-doc

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.767 | 0.267 | 0.544 |
| 5 | 0.767 | 0.160 | 0.544 |
| 10 | 0.767 | 0.080 | 0.544 |

## RAGAS (secondary)

- context_recall: 0.933
- context_precision: 0.784
- faithfulness: 1.000
- answer_relevancy: 0.856
- judge: gpt-4.1-mini (n_scored=15, n_errors=7)
