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

**Qdrant (important for Cloud Agents):** production / parallel agents **must** set `QDRANT_URL` (and optional `QDRANT_API_KEY`) to the **shared** remote Qdrant via Cursor secrets — do not invent a host, and do not rely on a fresh local compose DB. Shared collection is `research_chunks_v1`. Local `http://localhost:6333` is for solo laptop Step 0 only. See [`docs/shared-qdrant.md`](docs/shared-qdrant.md). `index_doc` skips re-embed when that `doc_id` + `chunk_strategy_id` + `embed_model` already has points unless you pass `--force`.

### 2. Docker (Qdrant + Langfuse) — solo laptop

One-shot (starts Colima if needed, waits for health):

```bash
./scripts/start_stack.sh              # or ./start.sh
./scripts/start_stack.sh --with-api   # also serve FastAPI on :8000
```

Manual:

```bash
docker compose up -d
curl -sf http://localhost:3000/api/public/health
# → {"status":"OK",...}
```

- Qdrant UI: http://localhost:6333/dashboard  
- Langfuse UI: http://localhost:3000 (sign in with `dev@example.com` / `changeme-local-only` from `.env.example`)  
- API (optional): `GET /health`, `POST /retrieve`, `POST /chat`, tutor routes under `/tutor/*`, UX improve under `/ux/*`, UI at `/ui/` — see [`docs/rag-db-usage-and-hosting.md`](docs/rag-db-usage-and-hosting.md) and [`docs/ux-self-improvement.md`](docs/ux-self-improvement.md). MCP demo lab: `python -m backend.mcp_tutor_server`. UX loop (weekly): `python -m scripts.run_ux_improve --weekly` — GHA Monday 06:00 UTC.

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

## URL docs ingest (Wave E Batch 3)

Allowlisted HTTPS library docs (`DocumentMeta.v1` `source=url`; no open crawl):

```bash
# LangChain example:
python -m scripts.ingest_url --slug langchain-python-docs
python -m scripts.validate_eval --doc-id url:langchain-python-docs
# Formal @k (needs OPENAI credits + Qdrant):
python -m scripts.index_doc --doc-id url:langchain-python-docs --from-lock
python -m scripts.run_eval --doc-id url:langchain-python-docs

# Ragas example:
python -m scripts.ingest_url --slug ragas-docs
python -m scripts.validate_eval --doc-id url:ragas-docs
python -m scripts.index_doc --doc-id url:ragas-docs --from-lock
python -m scripts.run_eval --doc-id url:ragas-docs

# OpenAI API example:
python -m scripts.ingest_url --slug openai-api-docs
python -m scripts.validate_eval --doc-id url:openai-api-docs
python -m scripts.index_doc --doc-id url:openai-api-docs --from-lock
python -m scripts.run_eval --doc-id url:openai-api-docs

# FastAPI example:
python -m scripts.ingest_url --slug fastapi-docs
python -m scripts.validate_eval --doc-id url:fastapi-docs
python -m scripts.index_doc --doc-id url:fastapi-docs --from-lock --batch
python -m scripts.run_eval --doc-id url:fastapi-docs --batch

# Qdrant example:
python -m scripts.ingest_url --slug qdrant-docs
python -m scripts.validate_eval --doc-id url:qdrant-docs
python -m scripts.index_doc --doc-id url:qdrant-docs --from-lock
python -m scripts.run_eval --doc-id url:qdrant-docs

# Hugging Face Transformers example:
python -m scripts.ingest_url --slug hf-transformers
python -m scripts.validate_eval --doc-id url:hf-transformers
python -m scripts.index_doc --doc-id url:hf-transformers --from-lock --batch
python -m scripts.run_eval --doc-id url:hf-transformers --batch

# vLLM example:
python -m scripts.ingest_url --slug vllm-docs
python -m scripts.validate_eval --doc-id url:vllm-docs
python -m scripts.index_doc --doc-id url:vllm-docs --from-lock --batch
python -m scripts.run_eval --doc-id url:vllm-docs --batch

# httpx + tenacity (PyPI / GitHub README) example:
python -m scripts.ingest_url --slug httpx-tenacity
python -m scripts.validate_eval --doc-id url:httpx-tenacity
python -m scripts.index_doc --doc-id url:httpx-tenacity --from-lock --batch
python -m scripts.run_eval --doc-id url:httpx-tenacity --batch

# LangSmith example:
python -m scripts.ingest_url --slug langsmith-docs
python -m scripts.validate_eval --doc-id url:langsmith-docs
python -m scripts.index_doc --doc-id url:langsmith-docs --from-lock --batch
python -m scripts.run_eval --doc-id url:langsmith-docs --batch
# Pydantic AI example:
python -m scripts.ingest_url --slug pydantic-ai-docs
python -m scripts.validate_eval --doc-id url:pydantic-ai-docs
python -m scripts.index_doc --doc-id url:pydantic-ai-docs --from-lock --batch
python -m scripts.run_eval --doc-id url:pydantic-ai-docs --batch

# Orca OSDI 2022 OA PDF (USENIX; not on arXiv):
python -m scripts.ingest_oa_pdf --slug orca-osdi22
python -m scripts.validate_eval --doc-id url:orca-osdi22
python -m scripts.index_doc --doc-id url:orca-osdi22 --from-lock --batch
python -m scripts.run_eval --doc-id url:orca-osdi22 --batch

# Docker Engine + Compose (Batch 6A):
python -m scripts.ingest_url --slug docker-docs
python -m scripts.validate_eval --doc-id url:docker-docs
python -m scripts.index_doc --doc-id url:docker-docs --from-lock --batch
python -m scripts.run_eval --doc-id url:docker-docs --batch

# Google SRE Book selected chapters (Batch 6B):
python -m scripts.ingest_url --slug sre-book
python -m scripts.validate_eval --doc-id url:sre-book
python -m scripts.index_doc --doc-id url:sre-book --from-lock --batch
python -m scripts.run_eval --doc-id url:sre-book --batch

# Kubernetes Concepts (Batch 6A; bounded seeds, no crawl):
python -m scripts.ingest_url --slug kubernetes-docs
python -m scripts.validate_eval --doc-id url:kubernetes-docs
python -m scripts.index_doc --doc-id url:kubernetes-docs --from-lock --batch
python -m scripts.run_eval --doc-id url:kubernetes-docs --batch

# Paxos Made Simple (Batch 7D OA PDF):
python -m scripts.ingest_oa_pdf --slug paxos-simple
python -m scripts.validate_eval --doc-id url:paxos-simple
python -m scripts.index_doc --doc-id url:paxos-simple --from-lock --batch
python -m scripts.run_eval --doc-id url:paxos-simple --batch

# gRPC docs (Batch 6B):
python -m scripts.ingest_url --slug grpc-docs
python -m scripts.validate_eval --doc-id url:grpc-docs
python -m scripts.index_doc --doc-id url:grpc-docs --from-lock --batch
python -m scripts.run_eval --doc-id url:grpc-docs --batch

# Google SRE Book (Batch 6B):
python -m scripts.ingest_url --slug sre-book
python -m scripts.validate_eval --doc-id url:sre-book
python -m scripts.index_doc --doc-id url:sre-book --from-lock --batch
python -m scripts.run_eval --doc-id url:sre-book --batch

# Reflexion (Batch 4B agents):
python -m rag.ingest --arxiv-id 2303.11366 --topics agents,llm --paper-type method
python -m scripts.validate_eval --doc-id arxiv:2303.11366
python -m scripts.index_doc --doc-id arxiv:2303.11366 --from-lock --batch
python -m scripts.run_eval --doc-id arxiv:2303.11366 --batch
```

Seeds live in `rag/ingest/url_seeds.py` / `rag/ingest/oa_pdf_seeds.py` / `data/seeds/seed_list.json`. Content SHA is stored in frozen `pdf_sha256`.

# Constitutional AI (Batch 4C):
python -m rag.ingest --arxiv-id 2212.08073 --topics llm --paper-type method
python -m scripts.validate_eval --doc-id arxiv:2212.08073
python -m scripts.index_doc --doc-id arxiv:2212.08073 --from-lock --batch
python -m scripts.run_eval --doc-id arxiv:2212.08073 --batch
# Self-Instruct (Batch 4C):
python -m rag.ingest --arxiv-id 2212.10560 --topics llm --paper-type method
python -m scripts.validate_eval --doc-id arxiv:2212.10560
python -m scripts.index_doc --doc-id arxiv:2212.10560 --from-lock --batch
python -m scripts.run_eval --doc-id arxiv:2212.10560 --batch
# InstructGPT (Batch 4C):
python -m rag.ingest --arxiv-id 2203.02155 --topics llm --paper-type method
python -m scripts.validate_eval --doc-id arxiv:2203.02155
python -m scripts.index_doc --doc-id arxiv:2203.02155 --from-lock --batch
python -m scripts.run_eval --doc-id arxiv:2203.02155 --batch
# DSPy (Batch 4C arXiv):
python -m rag.ingest --arxiv-id 2310.03714 --topics llm,agents --paper-type method
python -m scripts.validate_eval --doc-id arxiv:2310.03714
python -m scripts.index_doc --doc-id arxiv:2310.03714 --from-lock --batch
python -m scripts.run_eval --doc-id arxiv:2310.03714 --batch

# AWQ (Wave E Batch 7C):
python -m rag.ingest --arxiv-id 2306.00978 --topics llm,quantization,transformers --paper-type method
python -m scripts.validate_eval --doc-id arxiv:2306.00978
python -m scripts.index_doc --doc-id arxiv:2306.00978 --from-lock --batch
python -m scripts.run_eval --doc-id arxiv:2306.00978 --batch
# Apache Kafka docs (Batch 6B):
python -m scripts.ingest_url --slug kafka-docs
python -m scripts.validate_eval --doc-id url:kafka-docs
python -m scripts.index_doc --doc-id url:kafka-docs --from-lock --batch
python -m scripts.run_eval --doc-id url:kafka-docs --batch
# WebSocket RFC 6455 + MDN + nginx (Batch 6B):
python -m scripts.ingest_url --slug websocket-docs
python -m scripts.validate_eval --doc-id url:websocket-docs
python -m scripts.index_doc --doc-id url:websocket-docs --from-lock --batch
python -m scripts.run_eval --doc-id url:websocket-docs --batch
# Use The Index, Luke (Batch 6C):
python -m scripts.ingest_url --slug use-the-index-luke
python -m scripts.validate_eval --doc-id url:use-the-index-luke
python -m scripts.index_doc --doc-id url:use-the-index-luke --from-lock --batch
python -m scripts.run_eval --doc-id url:use-the-index-luke --batch
# Linux man-pages + Kernel docs (Batch 6C):
python -m scripts.ingest_url --slug linux-man7-kernel
python -m scripts.validate_eval --doc-id url:linux-man7-kernel
python -m scripts.index_doc --doc-id url:linux-man7-kernel --from-lock --batch
python -m scripts.run_eval --doc-id url:linux-man7-kernel --batch
# IETF TCP / HTTP / TLS RFCs (Batch 6C):
python -m scripts.ingest_url --slug ietf-tcp-http-tls
python -m scripts.validate_eval --doc-id url:ietf-tcp-http-tls
python -m scripts.index_doc --doc-id url:ietf-tcp-http-tls --from-lock --batch
python -m scripts.run_eval --doc-id url:ietf-tcp-http-tls --batch
# OWASP Top Ten + Cheat Sheets (Batch 6D; bounded seeds, no crawl):
python -m scripts.ingest_url --slug owasp-top-ten
python -m scripts.validate_eval --doc-id url:owasp-top-ten
python -m scripts.index_doc --doc-id url:owasp-top-ten --from-lock --batch
python -m scripts.run_eval --doc-id url:owasp-top-ten --batch
# Prometheus + OpenTelemetry (Batch 6D; bounded seeds, no crawl):
python -m scripts.ingest_url --slug prometheus-otel
python -m scripts.validate_eval --doc-id url:prometheus-otel
python -m scripts.index_doc --doc-id url:prometheus-otel --from-lock --batch
python -m scripts.run_eval --doc-id url:prometheus-otel --batch

# Python asyncio + threading (Batch 6D; bounded seeds, no crawl):
python -m scripts.ingest_url --slug python-concurrency
python -m scripts.validate_eval --doc-id url:python-concurrency
python -m scripts.index_doc --doc-id url:python-concurrency --from-lock --batch
python -m scripts.run_eval --doc-id url:python-concurrency --batch
# GitHub Actions + pytest (Batch 6D; bounded seeds, no crawl):
python -m scripts.ingest_url --slug actions-pytest
python -m scripts.validate_eval --doc-id url:actions-pytest
python -m scripts.index_doc --doc-id url:actions-pytest --from-lock --batch
python -m scripts.run_eval --doc-id url:actions-pytest --batch
```

Seeds live in `rag/ingest/url_seeds.py` / `rag/ingest/oa_pdf_seeds.py` / `data/seeds/seed_list.json`. Content SHA is stored in frozen `pdf_sha256`.

## Step 2 (chunk + index + retrieve)

Done when search returns chunks for *Attention Is All You Need* filtered by `doc_id` / `topics`.

```bash
# Requires OPENAI_API_KEY in .env (vectors are never faked)
python -m scripts.smoke_step2

# Or step-by-step:
python -m scripts.index_doc --doc-id arxiv:1706.03762
# If shared Qdrant already has this doc_id, index skips unless --force:
python -m scripts.index_doc --doc-id arxiv:1706.03762 --from-lock --force
python -m scripts.retrieve --query "What is multi-head attention?" \
  --doc-id arxiv:1706.03762 --topics transformers -k 5
```

**Locked default** `chunk_strategy_id`: `agentic_v1_c1000_o0_std` (LLM section-scoped smart chunking). Cheap alternative: `recursive_v1_c1000_o150_std`. See [`docs/chunk-strategy.md`](docs/chunk-strategy.md).

**Shared Qdrant:** Cloud agents use one remote `research_chunks_v1` (`QDRANT_URL` secret). See [`docs/shared-qdrant.md`](docs/shared-qdrant.md).

**Wave E cost:** OpenAI Batch API (`OPENAI_USE_BATCH=1` / `--batch`) for formal @k answers and multi-doc `--from-lock` embeds; prompt-prefix caching via stable system/protocol first. Interactive smoke stays sync. See [`docs/openai-batch-cache.md`](docs/openai-batch-cache.md).

Without `OPENAI_API_KEY`, chunking still runs and smoke exits `2` with a clear blocked note.

## Step 3 (gold eval set)

Done when `data/eval/` has 8–15 schema-valid, **PDF-verified** questions for *Attention Is All You Need* with `human_approved: true`. Validator rebuilds chunks from the PDF (or the locked agentic snapshot under `data/eval/locks/`) and rejects invented / empty / quote-mismatched gold (`rag/eval/integrity.py`). Quotes must match **in full** (no half-quote). Use `--skip-integrity` for schema-only checks.

```bash
python -m scripts.validate_eval --doc-id arxiv:1706.03762
# Schema only:
python -m scripts.validate_eval --doc-id arxiv:1706.03762 --skip-integrity
```

**Tests / CI:** `pytest -q` (incl. `tests/eval/`) and the same `validate_eval` command run in `.github/workflows/ci.yml` so gold integrity cannot regress silently.

See `data/eval/README.md` and `rag/models/eval_case.py`. Step 4 (RAGAS + @k) must not treat unapproved drafts as the metrics gate.

### Tests / CI

```bash
pip install -e ".[dev]"
pytest -q
```

GitHub Actions runs the same on `push` to `main` / `cursor/**` and PRs to `main` (no live OpenAI/Qdrant).

## Step 4 (eval harness)

Primary gate: classic **Recall@k / Precision@k / MRR@k** on gold chunk ids (`k ∈ {3,5,10}`). Secondary: RAGAS context recall/precision plus faithfulness / answer relevancy (answers generated from retrieved context). Artifacts land under `data/runs/<slug>/`. Attention gold is `human_approved` (14/14); use `--allow-draft` only for dry runs that include unapproved drafts.

```bash
# Index first (needs OPENAI_API_KEY + Qdrant)
python -m scripts.index_doc --doc-id arxiv:1706.03762

pip install -e ".[eval]"

# Approved-only metrics gate (default)
python -m scripts.run_eval --doc-id arxiv:1706.03762

# Optional draft dry-run (includes human_approved=false)
python -m scripts.run_eval --doc-id arxiv:1706.03762 --allow-draft
```

Without `OPENAI_API_KEY`, or with no indexed points for that `doc_id`/`chunk_strategy_id`, the harness exits `2` and writes a blocked run artifact — scores are never faked. Langfuse tags every eval span with `doc_id`, `chunk_strategy_id`, `embed_model`.

## Tests / CI

```bash
pip install -e ".[dev]"
pytest -q
```

Unit tests cover `metrics_atk` (including MRR@k), `filter_eval_cases`, gold-id fallback, harness blocked paths (no key / no approved / empty gold / empty doc-scoped index), and RAGAS secondary blocked/import failures — no live OpenAI or Qdrant required. Optional RAGAS install is only needed for live judge runs (`pip install -e ".[eval]"`). GitHub Actions runs the same `pytest -q` on push/PR.

## Step 5 (chunk ablation)

Compare 2–3 chunk strategies on the same gold + embed model; lock the default before multi-doc ingest.

```bash
python -m scripts.run_chunk_ablation --doc-id arxiv:1706.03762 --allow-draft
```

Implements `agentic` (LLM smart chunking), `section_aware`, `paragraph`, and `fixed` plus size/overlap sweeps; quote→chunk remapping keeps @k fair when boundaries change. Comparison lands in `data/runs/chunk_ablation_*.{json,md}`; recommendation in [`docs/chunk-strategy.md`](docs/chunk-strategy.md).

## Layout

```
rag/
  config/       # settings (Step 0)
  models/       # DocumentMeta, ChunkConfig, Chunk, EvalCase
  ingest/       # fetch/parse/chunk/embed/index
  retrieve/     # Qdrant upsert + filtered search
  observability/# Langfuse span helpers
  eval/         # gold loaders + @k + RAGAS harness (Step 4)
  graphs/       # LangGraph (later)
scripts/
  smoke_step0.py
  smoke_step2.py
  index_doc.py
  retrieve.py
  validate_eval.py
  run_eval.py
  run_chunk_ablation.py
docs/
  chunk-strategy.md      # locked default + ablation table
  openai-batch-cache.md  # Batch API + prompt prefix caching
data/
  raw/ meta/ eval/ runs/
```

## Dependencies

Declared in `pyproject.toml`. Core: `langchain`, `langchain-text-splitters`, `langgraph`, `pydantic`, `qdrant-client`, `langfuse`, `openai`. Optional: `ragas` via `pip install -e ".[eval]"`.

## Phase 1 notes

- First paper: *Attention Is All You Need* (`arxiv:1706.03762`)
- Observability: **Langfuse local Docker only** (not LangSmith)
- Collection: single dense `research_chunks_v1`; hybrid later

# Raft consensus (Batch 7D OA PDF):
python -m scripts.ingest_oa_pdf --slug raft-consensus
python -m scripts.validate_eval --doc-id url:raft-consensus
python -m scripts.index_doc --doc-id url:raft-consensus --from-lock --batch
python -m scripts.run_eval --doc-id url:raft-consensus --batch

# dynamo-sosp07 (Batch 7D OA PDF):
python -m scripts.ingest_oa_pdf --slug dynamo-sosp07
python -m scripts.validate_eval --doc-id url:dynamo-sosp07
python -m scripts.index_doc --doc-id url:dynamo-sosp07 --from-lock --batch
python -m scripts.run_eval --doc-id url:dynamo-sosp07 --batch

# spanner-osdi12 (Batch 7D OA PDF):
python -m scripts.ingest_oa_pdf --slug spanner-osdi12
python -m scripts.validate_eval --doc-id url:spanner-osdi12
python -m scripts.index_doc --doc-id url:spanner-osdi12 --from-lock --batch
python -m scripts.run_eval --doc-id url:spanner-osdi12 --batch

# mapreduce-osdi04 (Batch 7D OA PDF):
python -m scripts.ingest_oa_pdf --slug mapreduce-osdi04
python -m scripts.validate_eval --doc-id url:mapreduce-osdi04
python -m scripts.index_doc --doc-id url:mapreduce-osdi04 --from-lock --batch
python -m scripts.run_eval --doc-id url:mapreduce-osdi04 --batch

# cap-gilbert-lynch (Batch 7D OA PDF):
python -m scripts.ingest_oa_pdf --slug cap-gilbert-lynch
python -m scripts.validate_eval --doc-id url:cap-gilbert-lynch
python -m scripts.index_doc --doc-id url:cap-gilbert-lynch --from-lock --batch
python -m scripts.run_eval --doc-id url:cap-gilbert-lynch --batch

# pacelc-abadi (Batch 7D OA PDF):
python -m scripts.ingest_oa_pdf --slug pacelc-abadi
python -m scripts.validate_eval --doc-id url:pacelc-abadi
python -m scripts.index_doc --doc-id url:pacelc-abadi --from-lock --batch
python -m scripts.run_eval --doc-id url:pacelc-abadi --batch

