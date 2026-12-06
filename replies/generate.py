"""Write one reply per eval post with a served model.

    python generate.py --model tuned --base-url "$VLLM_SERVER_URL/v1" --posts eval/posts.jsonl --output replies.jsonl
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent / "strategy"))
from briefs import read_jsonl  # noqa: E402
from llm import chat, map_concurrent  # noqa: E402
from task import build_messages  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--api-key")
    parser.add_argument("--posts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    def run(row: dict[str, Any]) -> dict[str, Any]:
        reply = chat(args.model, build_messages(row["post"]), temperature=0.8, max_tokens=120, seed=args.seed,
                     base_url=args.base_url, api_key=args.api_key)
        return {"id": row["id"], "reply": reply.strip()}

    rows = [row for row in map_concurrent(run, read_jsonl(args.posts), workers=args.workers) if row]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print(f"{len(rows)} replies")
