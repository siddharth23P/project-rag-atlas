# project-rag-atlas

Phase 1 research RAG lab: **lock retrieval** (chunking + Qdrant + eval) before multi-agent product work.

Stack: OpenAI · LangChain · LangGraph · Pydantic · Qdrant · Langfuse (local Docker) · RAGAS (later).

## Step 0 (this scaffold)

Done when:

1. Local **Qdrant** is up and an empty collection `research_chunks_v1` can be created (dense vector `dense`, Cosine, dim 1536) with payload indexes for planned filters.
2. Local **Langfuse** accepts one **hello** smoke span.
3. You can run the steps below from a clean checkout.

Fetch/chunk/eval live in later steps — do not expect ingest here.

## Quick start

### 1. Env

```bash
cp .env.example .env
# Optional for Step 0: OPENAI_API_KEY (needed from Step 1+)
```

`.env.example` ships local-only Langfuse init keys (`pk-lf-local-smoke` / `sk-lf-local-smoke`) that match `docker-compose` bootstrap. Rotate before any shared host.

### 2. Docker (Qdrant + Langfuse)

```bash
docker compose up -d
```

Wait until Langfuse is healthy (often 1–3 minutes on first pull):

```bash
curl -sf http://localhost:3000/api/public/health
# → {"status":"OK",...}
```

- Qdrant UI: http://localhost:6333/dashboard  
- Langfuse UI: http://localhost:3000 (sign in with `dev@example.com` / `changeme-local-only` from `.env.example`)

### 3. Python + smoke

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .

python -m scripts.smoke_step0
```

Expected:

- `collection: created:research_chunks_v1` (or `exists:…` on re-run)
- `langfuse: ok:hello`
- `Step 0 smoke OK`

Re-running is idempotent for the collection; each run emits another hello span.

## Layout

```
rag/
  config/       # settings (Step 0)
  models/       # DocumentMeta etc. (Step 1)
  ingest/       # fetch/parse/chunk/upsert (Step 1+)
  retrieve/     # Qdrant search (Step 2+)
  eval/         # RAGAS + @k (Step 4)
  graphs/       # LangGraph (later)
scripts/
  smoke_step0.py
data/
  raw/ meta/ eval/ runs/
```

## Dependencies

Declared in `pyproject.toml`. Core: `langchain`, `langgraph`, `pydantic`, `qdrant-client`, `langfuse`, `openai`. Optional: `ragas` via `pip install -e ".[eval]"`.

## Phase 1 notes

- First paper: *Attention Is All You Need* (`arxiv:1706.03762`)
- Observability: **Langfuse local Docker only** (not LangSmith)
- Collection: single dense `research_chunks_v1`; hybrid later
