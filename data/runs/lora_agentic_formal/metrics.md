# LoRA formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2106.09685`
- run_id: `20261128T135059Z_arxiv_2106.09685_agentic_v1_c1000_o0_std`
- n_questions: 14 (approved-only)
- collection_points: 113
- note: post PR#18 nits — `lora_q01` minimal rematch (`c0108` only)

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.500 | 0.167 | 0.262 |
| 5 | 0.786 | 0.157 | 0.333 |
| 10 | 0.893 | 0.093 | 0.357 |

## RAGAS (secondary)

- context_recall: 1.000
- context_precision: 0.801
- faithfulness: 0.957
- answer_relevancy: 0.825
- judge: gpt-4.1-mini (n_scored=14, n_errors=7)
