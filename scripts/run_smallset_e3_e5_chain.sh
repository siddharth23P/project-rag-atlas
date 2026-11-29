#!/usr/bin/env bash
# Continue small-set upgrade evals after e2both: E3 → E4 → (selective re-embed) → E5.
set -euo pipefail
cd /Users/aditya/sid_projects/project-rag-atlas
OUT_DIR="/Users/aditya/Library/Application Support/Cursor/AgentStores/cursor_agent_stores/bc-03d2e9e9-de91-4d7d-b779-0f36288e915a/files/internal/retrieval-upgrade"
RUN_DIR="data/runs/retrieval-upgrade-smallset"
mkdir -p "$OUT_DIR" "$RUN_DIR"
PY=".venv/bin/python"

run_exp() {
  local exp="$1"
  echo "=== START ${exp} $(date '+%Y-%m-%d %H:%M:%S %Z') ==="
  "$PY" -m scripts.run_smallset_upgrade_eval \
    --experiment "$exp" \
    --out "${RUN_DIR}/${exp}.jsonl" \
    2>&1 | tee "${OUT_DIR}/${exp}.log"
  cp -f "${RUN_DIR}/${exp}.jsonl" "${RUN_DIR}/${exp}.summary.json" "$OUT_DIR/" || true
  echo "=== DONE ${exp} $(date '+%Y-%m-%d %H:%M:%S %Z') ==="
}

run_exp e3
run_exp e4

# E5: selective contextual re-embed on stubborn docs if still soft after E4
STUBBORN=(arxiv:2211.09110 arxiv:2309.17453 url:dynamo-sosp07)
echo "=== selective re-embed for E5 $(date '+%Y-%m-%d %H:%M:%S %Z') ==="
"$PY" -m scripts.selective_contextual_reembed \
  --doc-id arxiv:2211.09110 \
  --doc-id arxiv:2309.17453 \
  --doc-id url:dynamo-sosp07 \
  2>&1 | tee "${OUT_DIR}/e5_reembed.log"
echo "=== re-embed done ==="

run_exp e5
echo "=== CHAIN COMPLETE $(date '+%Y-%m-%d %H:%M:%S %Z') ==="
