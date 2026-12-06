#!/usr/bin/env bash
# Serve a model on vLLM, optionally with a LoRA adapter, and score it with evaluate.py.
#   bash strategy/serve_and_eval.sh MODEL BRIEFS OUTPUT_DIR [ADAPTER]     (SEEDS="0 1 2" by default, LIMIT caps the briefs)
set -euo pipefail
model=$1; briefs=$2; output=$3; adapter=${4:-}
here=$(cd "$(dirname "$0")" && pwd)
serve=(--port 8000 --max-model-len 4096 --dtype bfloat16)
served=$model
if [ -n "$adapter" ]; then
  serve+=(--enable-lora --max-lora-rank 64 --lora-modules "tuned=$adapter")
  served=tuned
fi
vllm serve "$model" "${serve[@]}" > /tmp/vllm.log 2>&1 &
server=$!
trap 'kill $server 2>/dev/null || true' EXIT
until python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)" 2>/dev/null; do
  kill -0 $server 2>/dev/null || { tail -n 60 /tmp/vllm.log; echo "vLLM exited before it was ready" >&2; exit 1; }
  sleep 5
done
# shellcheck disable=SC2086
VLLM_SERVER_URL=http://localhost:8000 python3 "$here/evaluate.py" ${adapter:+--model tuned} --briefs "$briefs" \
  --output "$output" --seeds ${SEEDS:-0 1 2} ${LIMIT:+--limit $LIMIT}
