#!/usr/bin/env bash
# Serve a model on vLLM, optionally with a LoRA adapter, and run the general-ability check.
#   bash strategy/serve_and_general.sh MODEL OUTPUT_FILE [ADAPTER]
set -euo pipefail
model=$1; output=$2; adapter=${3:-}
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
python3 "$here/general_check.py" --model "$served" --base-url http://localhost:8000/v1 --output "$output"
