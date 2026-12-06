# RAG DB — usage and hosting

Practical guide for the shared retrieval corpus in this repo. Companion: [`shared-qdrant.md`](./shared-qdrant.md) · small-set upgrade results live in the Project store (`docs/retrieval-upgrade-smallset.md`).

---

## What you have

| Item | Value |
|------|--------|
| Collection | `research_chunks_v1` |
| Points | ~**18 225** |
| Docs | **79** `doc_id`s |
| Dense vector | named `dense`, **1536-d**, Cosine |
| Embed model | `text-embedding-3-small` |
| Chunk strategy (formal) | `agentic_v1_c1000_o0_std` |
| Lexical payload | `special_tokens` (KEYWORD) — hybrid C1 |
| Optional sparse sidecar | `research_chunks_v1_lexical` (C2 specials-only sparse; experiment only) |

Each point is one chunk with payload (`doc_id`, `chunk_id`, `text`, topics, etc.). Formal @k eval is **doc_id-scoped** (filter by `doc_id`).

---

## Secrets (never commit)

Copy `.env.example` → `.env`. Keep secrets out of git:

| Env | Purpose |
|-----|---------|
| `OPENAI_API_KEY` | Embeddings + chat / rewrite |
| `QDRANT_URL` | Qdrant REST base |
| `QDRANT_API_KEY` | Optional; set if cluster requires it |
| Langfuse keys | Local observability only |

Cursor Cloud Agents: put `OPENAI_API_KEY` / shared `QDRANT_URL` in **Cursor secrets**, not in committed files.

---

## Env vars (retrieve + Qdrant)

```bash
QDRANT_URL=http://localhost:6333          # or shared remote / tunnel
QDRANT_COLLECTION=research_chunks_v1
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIM=1536

# Formal default today — leave dense until gates approved
RETRIEVE_MODE=dense
RETRIEVE_RERANK=0

# Recommended experimental stack from small-set (E1k50) — flag-gated only
# RETRIEVE_MODE=hybrid
# RETRIEVE_RERANK=1
# RETRIEVE_RERANK_MODEL=BAAI/bge-reranker-v2-m3
# RETRIEVE_K_DENSE=50
# RETRIEVE_K_LEX=50
# RETRIEVE_C1_LEX=1
# RETRIEVE_SPARSE=0
```

Hybrid / CE extras need: `uv pip install -e '.[dev,rerank]'` (or `pip install -e '.[rerank]'`).

---

## Start stack on Mac (one script)

Shared Mac corpus uses the **Docker volume** behind compose (not a fresh empty DB). Prefer the startup script — it starts Colima if needed, brings up Compose, and waits for health:

```bash
cd /path/to/project-rag-atlas
./scripts/start_stack.sh              # Colima + Qdrant + Langfuse
./scripts/start_stack.sh --qdrant-only
./scripts/start_stack.sh --with-api   # also uvicorn backend.app:app on :8000
# or: ./start.sh --with-api
```

Manual equivalent:

```bash
colima start
docker compose up -d                  # or: docker compose up -d qdrant
curl -s http://localhost:6333/collections/research_chunks_v1 | python3 -m json.tool
# expect points_count ≈ 18225, status green, payload_schema includes special_tokens
curl -sf http://localhost:3000/api/public/health
```

Dashboards: Qdrant http://localhost:6333/dashboard · Langfuse http://localhost:3000 (`dev@example.com` / `changeme-local-only`).

If Colima was stopped (sleep / update), re-run `./scripts/start_stack.sh` — the volume usually keeps the collection.

### Backend API (retrieve + LangGraph chat + adaptive tutor)

Modules under `backend/`:

| File | Role |
|------|------|
| `backend/app.py` | FastAPI entry (`uvicorn backend.app:app`) — schemas, health, `/retrieve`, `/chat`, `/tutor/*`, `/ui` |
| `backend/graph.py` | LangGraph retrieve → generate (`gpt-4.1-mini`) with Langfuse `traced_span` |
| `backend/tutor.py` | Adaptive tutor: diagnostic → graph mind map → 5-topic chapter → test → advance |
| `backend/mind_graph.py` | Knowledge graph memory (nodes + prereq/related/mastery edges) |
| `backend/demo_lab.py` | Interactive demo + lesson registry (MCP-shared) |
| `backend/mcp_tutor_server.py` | Stdio MCP for agents to register demos / lesson sections |
| `frontend/` | Bright ATLAS tutor UI + live algo demos + graph viz |

Formal retrieve default stays **dense** via `RETRIEVE_MODE`.

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/health` | Qdrant + Langfuse reachability + collection point count |
| `POST` | `/retrieve` | Hybrid/dense retrieve via `rag.retrieve` against `research_chunks_v1` |
| `POST` | `/chat` | LangGraph: retrieve → generate |
| `POST` | `/tutor/diagnostic/start` | Start diagnostic (RAG + Chat questions; no hints) |
| `POST` | `/tutor/diagnostic/answer` | Score answer via Decisions (`gpt-6-luna`); advance / mind map |
| `GET` | `/tutor/chapter` | Generate/get chapter with **exactly 5** topics |
| `POST` | `/tutor/test` | Grade test (Decisions); queue N+2 deferred coaching (no immediate explain) |
| `POST` | `/tutor/advance` | Materialize next chapter from plan |
| `GET` | `/tutor/next-chapter` | Next-chapter plan from Decisions |
| `GET` | `/tutor/mind-map` | Graph knowledge memory (nodes + edges) |
| `GET` | `/tutor/session` | Session status snapshot |
| `GET` | `/ui/` | Interactive tutor frontend |

Tutor sessions: `data/tutor_sessions/`; demo lab: `data/tutor_lab/` (both gitignored). MCP: `python -m backend.mcp_tutor_server`. Model split: Decisions = `gpt-6-luna`; Chat = `gpt-4.1-mini`; embed = `text-embedding-3-small`.

```bash
# after stack is up
uvicorn backend.app:app --host 127.0.0.1 --port 8000
# or: ./scripts/start_stack.sh --with-api

curl -s http://127.0.0.1:8000/health | python3 -m json.tool
curl -s http://127.0.0.1:8000/retrieve -H 'Content-Type: application/json' \
  -d '{"query":"What is multi-head attention?","k":5,"doc_id":"arxiv:1706.03762"}'
curl -s http://127.0.0.1:8000/chat -H 'Content-Type: application/json' \
  -d '{"query":"What is multi-head attention?","k":5,"doc_id":"arxiv:1706.03762"}'
```

Secrets stay in `.env` (`OPENAI_API_KEY`, Langfuse keys, `QDRANT_URL`) — never commit them.

---

## Snapshot / Drive restore (no re-embed)

Prefer restore over re-embedding locked docs.

1. Package under `exports/research_chunks_v1_wave-e_2026-11-29/` (see `RESTORE.md` there) or Project store media snapshots.
2. Start Qdrant, then recover:

```bash
# Example — adjust SNAP filename from the package
SNAP=research_chunks_v1-….snapshot
docker cp "exports/.../qdrant/${SNAP}" project-rag-atlas-qdrant-1:/qdrant/snapshots/${SNAP}

curl -X PUT "http://localhost:6333/collections/research_chunks_v1/snapshots/recover" \
  -H 'Content-Type: application/json' \
  -d "{\"location\":\"file:///qdrant/snapshots/${SNAP}\"}"

curl -s http://localhost:6333/collections/research_chunks_v1 | python3 -c \
  "import sys,json; r=json.load(sys.stdin)['result']; print(r['points_count'], r['status'])"
```

Also see store media: `qdrant-research_chunks_v1*.snapshot` (pre-hybrid / full).

---

## Query the DB

### CLI (uses `RETRIEVE_*` from env)

```bash
python -m scripts.retrieve \
  --query "What is multi-head attention?" \
  --doc-id arxiv:1706.03762 \
  -k 5
```

Mode/rerank follow env (`RETRIEVE_MODE`, `RETRIEVE_RERANK`, …). For a one-off hybrid+CE trial without editing `.env`:

```bash
RETRIEVE_MODE=hybrid RETRIEVE_RERANK=1 \
RETRIEVE_RERANK_MODEL=BAAI/bge-reranker-v2-m3 \
RETRIEVE_K_DENSE=50 RETRIEVE_K_LEX=50 \
python -m scripts.retrieve --query "attention sink" --doc-id arxiv:2309.17453 -k 5
```

### Python API

```python
from rag.retrieve.search import retrieve

hits = retrieve(
    "attention sink",
    k=5,
    doc_id="arxiv:2309.17453",
    chunk_strategy_id="agentic_v1_c1000_o0_std",
    mode="hybrid",   # or None → settings
    rerank=True,
)
```

### Eval (retrieval-only gates)

```bash
python -m scripts.run_eval --doc-id arxiv:1706.03762 --skip-ragas \
  --retrieve-mode hybrid --rerank
# exit 3 = gate fail (R@3≥0.80 and R@5≥0.95)
```

Small-set upgrade driver: `python -m scripts.run_smallset_upgrade_eval --experiment e1k50`.

---

## Index a new doc (without re-embedding locked ones)

```bash
# Ingest → validate gold → index from lock (Batch OK)
python -m scripts.ingest_arxiv --arxiv-id 1706.03762   # or ingest_url --slug …
python -m scripts.validate_eval --doc-id arxiv:1706.03762
python -m scripts.index_doc --doc-id arxiv:1706.03762 --from-lock --batch
```

`index_doc` **skips** when the same `doc_id` + `chunk_strategy_id` + `embed_model` already has points (`skipped: true`). Force replace only when intentional:

```bash
python -m scripts.index_doc --doc-id arxiv:… --from-lock --batch --force
```

Prefs: do not re-embed locked docs unless strategy or source content changes. Prefer payload updates (`special_tokens`, `chunk_context`) when possible.

Hybrid C1 backfill (payload only):

```bash
python -m scripts.backfill_special_tokens
```

---

## Eval gates

| Metric | Floor |
|--------|------:|
| R@3 | ≥ 0.80 |
| R@5 | ≥ 0.95 |

Retrieval-only product focus (`--skip-ragas`). Formal path remains **dense** until gates clear **and** you approve a default flip.

---

## Recommended retrieve stack (small-set, 2026-11-29)

From finished E1/E2 ablations (16-doc set; A2 was 1/16 over floor):

| Keep | Setting |
|------|---------|
| Mode | `hybrid` |
| Lexical | C1 `special_tokens` (`RETRIEVE_C1_LEX=1`) |
| Rerank | `BAAI/bge-reranker-v2-m3` |
| Oversample | `RETRIEVE_K_DENSE=50`, `RETRIEVE_K_LEX=50` |
| Sparse C2 | optional (`RETRIEVE_SPARSE=1` + sidecar) — same 9/16, slight R@5 bump |

**Do not** change committed defaults / CI formal path without approval. Use env overrides for experiments.

Details: Project store `docs/retrieval-upgrade-smallset.md`.

---

## Hosting options

| Option | When | Notes |
|--------|------|--------|
| **Local Colima + `docker compose` Qdrant** | Solo Mac / shared laptop corpus | Default `QDRANT_URL=http://localhost:6333`; data in compose volume |
| **Remote Qdrant** (VM / Qdrant Cloud / tunnel) | Cloud agents, multi-machine | Set `QDRANT_URL` (+ API key) in secrets; see [`shared-qdrant.md`](./shared-qdrant.md). HTTPS tunnels: port **443** or omit port |
| **Snapshot + restore** | New machine / disaster recovery | Prefer over full re-embed; Drive package under `exports/` |

Do **not** point parallel agents at disposable empty compose instances — that forks the corpus and wastes embed spend.

---

## Quick checklist

1. `./scripts/start_stack.sh` (or `colima start` → `docker compose up -d`)  
2. Confirm ~18225 points + `special_tokens` in payload schema  
3. `.env` has `OPENAI_API_KEY` + `QDRANT_URL` (no secrets in git)  
4. Query via `scripts.retrieve`, `retrieve()`, or `POST /retrieve`  
5. Optional chat graph: `./scripts/start_stack.sh --with-api` → `POST /chat`  
6. New docs: `--from-lock --batch`; skip if already indexed  
7. Experimental hybrid+BGE K=50 via env only until default flip approved  
