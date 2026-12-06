#!/usr/bin/env bash
# Serve a model on vLLM, optionally with a LoRA adapter, and write one reply per eval post.
#   bash replies/serve_and_generate.sh MODEL POSTS OUTPUT_FILE [ADAPTER]     (SAMPLES=1 by default)
set -euo pipefail
model=$1; posts=$2; output=$3; adapter=${4:-}
here=$(cd "$(dirname "$0")" && pwd)
serve=(--port 8000 --max-model-len 2048 --dtype bfloat16)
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
python3 "$here/generate.py" --model "$served" --base-url http://localhost:8000/v1 --api-key EMPTY \
  --posts "$posts" --output "$output" --samples "${SAMPLES:-1}"
