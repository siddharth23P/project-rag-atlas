# Shared Qdrant (multi-agent)

**BLUF:** Cloud / parallel Wave E agents must write embeddings to **one** shared Qdrant collection — not a fresh local `docker compose` instance per agent.

## Collection

| Setting | Value |
|---------|--------|
| Collection | `research_chunks_v1` (env `QDRANT_COLLECTION`) |
| Vector | named `dense`, Cosine, dim 1536 (`text-embedding-3-small`) |
| Identity | payload `doc_id` (+ `chunk_strategy_id` for ablation coexistence) |

## Env

Production / Cursor Cloud Agents **must** set:

```bash
# Cloudflare HTTPS tunnel: :443 or omit port (client normalizes port-less https → 443)
QDRANT_URL=https://YOUR-SHARED-QDRANT-HOST.trycloudflare.com
# Direct / compose REST:
# QDRANT_URL=http://YOUR-SHARED-QDRANT-HOST:6333
QDRANT_API_KEY=                                   # optional; set if the cluster requires it
QDRANT_COLLECTION=research_chunks_v1
```

For HTTPS reverse proxies / Cloudflare quick tunnels, use **`:443`** (or omit the port — `get_qdrant_client` / `normalize_qdrant_url` pin port-less `https://` to 443 and set `prefer_grpc=False`). A bare `https://host` without that fix makes `qdrant-client` dial **6333** and fail with network errors. Local `docker compose` Qdrant (`http://localhost:6333`) is for **solo laptop** Step 0 / smoke only. Leaving the default localhost URL on a cloud agent creates an isolated empty DB and wastes embed cost.

## Skip re-embed

`python -m scripts.index_doc …` checks whether `research_chunks_v1` already has points for that **`doc_id` + `chunk_strategy_id` + `embed_model`** (same scope as strategy-scoped replace). If yes, it **skips** chunk/embed/upsert (exit 0, `skipped: true`) so a second agent does not re-pay for vectors. Points for another strategy on the same doc do **not** trigger skip — ablation / `--from-lock` agentic can still upsert.

Re-index / replace intentionally:

```bash
python -m scripts.index_doc --doc-id arxiv:2211.17192 --from-lock --batch --force
```

## Ops notes

- Prefer `--from-lock --batch` for formal @k so lock chunk ids match gold.
- Filter retrieval by `doc_id` when comparing within-doc metrics.
- Do not point agents at disposable compose Qdrant when sharing a corpus.
