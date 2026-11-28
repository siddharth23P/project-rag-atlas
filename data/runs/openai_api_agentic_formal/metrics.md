# OpenAI API docs formal @k — BLOCKED

**doc_id:** `url:openai-api-docs`  
**strategy:** `agentic_v1_c1000_o0_std` (714 locked chunks; integrity OK)  
**gate:** approved gold 15/15

## Status

Formal Recall@k / Precision@k / MRR@k and RAGAS **not run**: OpenAI API returned **429 no credits** for both chat (agentic split fell back to recursive) and embeddings. Vectors are never faked.

Re-run when credits are available:

```bash
python -m scripts.index_doc --doc-id url:openai-api-docs --from-lock
python -m scripts.run_eval --doc-id url:openai-api-docs
```

Artifacts: lock under `data/eval/locks/agentic_v1_c1000_o0_std_url_openai-api-docs.chunks.json`.
