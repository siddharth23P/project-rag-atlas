# QLoRA formal @k (agentic_v1_c1000_o0_std)

- doc_id: `arxiv:2305.14314`
- run_id: `20261128T143035Z_arxiv_2305.14314_agentic_v1_c1000_o0_std`
- n_questions: 14 (approved-only)
- collection_points: 132
- note: Wave E Batch 2 — locked strategy; coverage chunks for abstract/intro spans omitted by agentic windows

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.536 | 0.190 | 0.429 |
| 5 | 0.679 | 0.143 | 0.464 |
| 10 | 0.750 | 0.079 | 0.474 |

## RAGAS (secondary)

- context_recall: 0.929
- context_precision: 0.726
- faithfulness: 0.982
- answer_relevancy: 0.821
- judge: gpt-4.1-mini (n_scored=14, n_errors=7)
