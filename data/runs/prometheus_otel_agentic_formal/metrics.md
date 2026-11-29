# Prometheus + OpenTelemetry docs formal @k

**doc_id:** `url:prometheus-otel`  
**strategy:** `agentic_v1_c1000_o0_std` (246 locked chunks; integrity OK; 1 coverage carve)  
**gate:** approved gold 15/15  
**run_id:** `20261129T030455Z_url_prometheus-otel_agentic_v1_c1000_o0_std`

## Classic @k

| k | Recall@k | Precision@k | MRR@k |
|---|----------|-------------|-------|
| 3 | 0.700 | 0.244 | 0.522 |
| 5 | 0.800 | 0.173 | 0.539 |
| 10 | 0.900 | 0.100 | 0.561 |

## RAGAS (secondary)

- context_recall=1.000
- context_precision=—
- faithfulness=—
- answer_relevancy=—
- n_scored=4 / n_errors=15 (judge=gpt-4.1-mini)
- note: RAGAS incomplete (OpenAI 429 / credits exhausted on retry); @k gate complete

## Notes

Live agentic split (`llm_ok=74`, `llm_fallback=0`); **1 coverage carve** (o11y_q01 Prometheus definition). Indexed via `--from-lock --batch` into shared `research_chunks_v1` (+246 points; collection_points reported at index time 11557). Compare within-doc, not 1:1 to Attention. Two multi_hop_within_doc Prom↔OTel questions.
