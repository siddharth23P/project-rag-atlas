# Orca (OSDI 2022) formal @k

**doc_id:** `url:orca-osdi22`  
**strategy:** `agentic_v1_c1000_o0_std` (127 locked chunks; integrity OK)  
**gate:** approved gold 15/15  
**run_id:** `20261128T182211Z_url_orca-osdi22_agentic_v1_c1000_o0_std`  
**path:** Batch embeds + Batch answer gen (`--batch`)  
**source:** USENIX OA PDF (not on arXiv)

## Classic @k

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.433 | 0.156 | 0.300 |
| 5 | 0.567 | 0.120 | 0.330 |
| 10 | 0.767 | 0.087 | 0.360 |

## RAGAS (secondary)

- context_recall=1.000
- context_precision=0.714
- faithfulness=0.950
- answer_relevancy=0.836
- n_scored=15 / n_errors=7 (judge=gpt-4.1-mini)

## Notes

OA PDF from `www.usenix.org`; live agentic split (`llm_ok=24`, `llm_fallback=0`) + 4 coverage carves. Indexed via `--from-lock --batch`. Mislisted arxiv:2302.10980 corrected.
