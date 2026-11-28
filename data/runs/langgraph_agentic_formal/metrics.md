# LangGraph (`url:langgraph`) formal @k — BLOCKED

**Strategy:** `agentic_v1_c1000_o0_std` (locked snapshot; 333 chunks)  
**Gold:** 14/14 `human_approved` (URL/markdown-verified quotes)  
**Status:** Step 4 live metrics **not run** — OpenAI org returned `429 You have no credits remaining` for both embeddings and chat (2026-11-28).

Per agents.md hard rule 1: scores are never faked. Re-run after credits:

```bash
python -m scripts.index_doc --doc-id url:langgraph --from-lock
python -m scripts.run_eval --doc-id url:langgraph
```

Then replace this note with Recall/Precision/MRR@k + RAGAS from the harness artifact.
