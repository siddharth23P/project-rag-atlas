# Gold evaluation sets (Step 3)

Per-document gold questions for retrieval / chunk ablation. **LLM drafts are not gold until a human sets `human_approved: true`.**

## File layout

One JSON file per doc, slug matching metadata:

```
data/eval/arxiv_1706.03762.json
```

Validated by Pydantic models in `rag/models/eval_case.py` (`EvalSet` / `EvalCase` / `RelevantAnchor`).

Load:

```bash
python -m scripts.validate_eval --doc-id arxiv:1706.03762
```

## Schema (eval_v1)

| Field | Notes |
|-------|--------|
| `schema_version` | Always `eval_v1` |
| `doc_id` / `title` | Must match `DocumentMeta` |
| `chunk_strategy_id` | Strategy used when mapping `chunk_ids` (provisional until Step 5 freeze) |
| `human_approved` | File-level gate; false until every question is approved |
| `questions[]` | 8–15 cases |

Per question:

| Field | Notes |
|-------|--------|
| `question_id` | Stable id, e.g. `attn_q01` |
| `question` | Natural-language query |
| `answer_reference` | Short gold claims (for faithfulness / context recall later) |
| `relevant_anchors` | Prefer **page + section + quote**; also `chunk_ids` when mapped |
| `relevant_chunk_ids` | Flattened ids for @k harness (auto-filled from anchors if omitted) |
| `question_type` | `factual` \| `definition` \| `method` \| `multi_hop_within_doc` |
| `difficulty` | `easy` \| `medium` \| `hard` |
| `human_approved` | Must stay `false` until user review |
| `approved_by` / `approved_at` | Only when approved |

Coverage target (from Phase 1 research): ~40% factual, ~20% definition, ~30% method, ≥1 multi-hop within the same paper.

## Approval workflow

1. Draft JSON (this step) with `human_approved: false`.
2. Human edits wrong anchors / soft questions.
3. Set each question (and the file) to `human_approved: true` with `approved_by` + `approved_at`.
4. Step 4 metrics gate must not treat unapproved drafts as frozen gold.

## Step 4 harness

```bash
# Approved-only (default metrics gate)
python -m scripts.run_eval --doc-id arxiv:1706.03762

# Dry-run on drafts
python -m scripts.run_eval --doc-id arxiv:1706.03762 --allow-draft
```

Requires `OPENAI_API_KEY`, indexed Qdrant points, and `pip install -e ".[eval]"` for RAGAS. Run JSON → `data/runs/<slug>/`.
