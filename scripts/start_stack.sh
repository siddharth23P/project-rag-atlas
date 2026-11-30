#!/usr/bin/env bash
# Start local Colima + Qdrant + Langfuse (and optionally the RAG API).
#
# Usage:
#   ./scripts/start_stack.sh              # Colima + compose stack, wait for health
#   ./scripts/start_stack.sh --with-api   # also start FastAPI on :8000
#   ./scripts/start_stack.sh --qdrant-only
#   ./start.sh                            # same as scripts/start_stack.sh
#
# Env:
#   API_HOST=127.0.0.1  API_PORT=8000  COMPOSE_PROJECT_NAME=project-rag-atlas
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

WITH_API=0
QDRANT_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --with-api) WITH_API=1 ;;
    --qdrant-only) QDRANT_ONLY=1 ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown arg: $arg (try --help)" >&2
      exit 2
      ;;
  esac
done

API_HOST="${API_HOST:-127.0.0.1}"
API_PORT="${API_PORT:-8000}"
QDRANT_URL="${QDRANT_URL:-http://localhost:6333}"
LANGFUSE_HOST="${LANGFUSE_HOST:-http://localhost:3000}"
COLLECTION="${QDRANT_COLLECTION:-research_chunks_v1}"

log() { printf '[start_stack] %s\n' "$*"; }

ensure_colima() {
  if ! command -v colima >/dev/null 2>&1; then
    log "colima not found — assuming Docker Desktop / another engine"
    return 0
  fi
  if colima status 2>/dev/null | grep -qi 'Running'; then
    log "Colima already running"
    return 0
  fi
  log "Starting Colima…"
  colima start
}

wait_http() {
  local url="$1" name="$2" attempts="${3:-60}" sleep_s="${4:-2}"
  local i
  for ((i = 1; i <= attempts; i++)); do
    if curl -sf "$url" >/dev/null 2>&1; then
      log "$name healthy ($url)"
      return 0
    fi
    sleep "$sleep_s"
  done
  log "TIMEOUT waiting for $name at $url"
  return 1
}

ensure_colima

if ! command -v docker >/dev/null 2>&1; then
  echo "docker not on PATH" >&2
  exit 1
fi

if [[ ! -f .env ]]; then
  if [[ -f .env.example ]]; then
    log "No .env — copying .env.example (edit secrets as needed)"
    cp .env.example .env
  else
    log "WARNING: no .env or .env.example"
  fi
fi

if [[ "$QDRANT_ONLY" -eq 1 ]]; then
  log "Starting Qdrant only…"
  docker compose up -d qdrant
else
  log "Starting Qdrant + Langfuse stack…"
  docker compose up -d
fi

log "Waiting for Qdrant…"
wait_http "${QDRANT_URL%/}/collections" "Qdrant" 40 2 || exit 1

# Collection may be empty on a fresh volume; still report status.
if curl -sf "${QDRANT_URL%/}/collections/${COLLECTION}" >/dev/null 2>&1; then
  log "Collection ${COLLECTION} present"
  curl -s "${QDRANT_URL%/}/collections/${COLLECTION}" \
    | python3 -c "import sys,json; r=json.load(sys.stdin).get('result',{}); print(f\"[start_stack] points={r.get('points_count')} status={r.get('status')}\")" \
    2>/dev/null || true
else
  log "Collection ${COLLECTION} not found yet (restore snapshot or index_doc)"
fi

if [[ "$QDRANT_ONLY" -eq 0 ]]; then
  log "Waiting for Langfuse…"
  wait_http "${LANGFUSE_HOST%/}/api/public/health" "Langfuse" 90 3 || exit 1
fi

log "Stack ready."
log "  Qdrant:   ${QDRANT_URL}/dashboard"
if [[ "$QDRANT_ONLY" -eq 0 ]]; then
  log "  Langfuse: ${LANGFUSE_HOST}  (dev@example.com / changeme-local-only)"
fi

if [[ "$WITH_API" -eq 1 ]]; then
  if [[ -x "$ROOT/.venv/bin/uvicorn" ]]; then
    UVICORN="$ROOT/.venv/bin/uvicorn"
  elif command -v uvicorn >/dev/null 2>&1; then
    UVICORN="uvicorn"
  else
    echo "uvicorn not found — pip/uv install -e '.[api]' (or fastapi+uvicorn)" >&2
    exit 1
  fi
  log "Starting API on http://${API_HOST}:${API_PORT} …"
  log "  GET  /health"
  log "  POST /retrieve"
  log "  POST /chat  (alias POST /graph/invoke)"
  exec "$UVICORN" backend.app:app --host "$API_HOST" --port "$API_PORT"
fi
