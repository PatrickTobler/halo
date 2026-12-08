#!/usr/bin/env bash
# Serve a model on vLLM and score it with evaluate.py.
#   bash replies/serve_and_eval.sh MODEL OUTPUT_DIR      (needs OPENROUTER_API_KEY for the judges)
set -euo pipefail
model=$1; output=$2
here=$(cd "$(dirname "$0")" && pwd)
vllm serve "$model" --port 8000 --max-model-len 2048 --dtype bfloat16 > /tmp/vllm.log 2>&1 &
server=$!
trap 'kill $server 2>/dev/null || true' EXIT
until python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)" 2>/dev/null; do
  kill -0 $server 2>/dev/null || { tail -n 60 /tmp/vllm.log; echo "vLLM exited before it was ready" >&2; exit 1; }
  sleep 5
done
VLLM_SERVER_URL=http://localhost:8000 python3 "$here/evaluate.py" --output "$output"
