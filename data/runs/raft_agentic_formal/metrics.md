# Raft consensus formal @k — BLOCKED

- doc_id: `url:raft-consensus`
- lock: `agentic_v1_c1000_o0_std` · **116** chunks
- gold: 12/12 human_approved
- **blocked:** OpenAI billing hard limit (no Batch embed / run_eval)
- resume: `index_doc --from-lock --batch` then `run_eval --batch` (no `--force`); flip seed `docs[]` → `done` in same PR as live metrics
