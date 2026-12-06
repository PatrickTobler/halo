"""Score sampled replies with the judge and write offline GRPO groups.

    python build_grpo.py data/train_posts.jsonl SAMPLES.jsonl data/grpo.jsonl --judge openai/gpt-5-mini

Reward per reply: 0 if any judge calls it off-topic, otherwise 1 plus the number of judges that named the human
reply as the AI one. Groups whose replies all score the same are dropped.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent / "strategy"))
from briefs import read_jsonl  # noqa: E402
from detect import judge_row  # noqa: E402
from llm import map_concurrent  # noqa: E402
from task import build_messages  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("posts", type=Path)
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--judge", nargs="+", required=True)
    args = parser.parse_args()

    posts = {row["id"]: row for row in read_jsonl(args.posts)}
    samples: dict[tuple[str, str], dict[str, Any]] = {}
    for row in read_jsonl(args.samples):
        if row["reply"]:
            samples.setdefault((row["id"], row["reply"]), posts[row["id"]] | {
                "post_id": row["id"], "id": f"{row['id']}/{row['seed']}", "reply": row["reply"]})
    def score(row: dict[str, Any]) -> dict[str, Any]:
        verdicts = [judge_row(judge, row) for judge in args.judge]
        on_topic = all(verdict["on_topic"] for verdict in verdicts)
        return row | {"reward": float(on_topic * (1 + sum(verdict["fooled"] for verdict in verdicts)))}

    verdicts = map_concurrent(score, list(samples.values()), workers=32)
    groups: dict[str, list[dict[str, Any]]] = {}
    for verdict in verdicts:
        if verdict:
            groups.setdefault(verdict["post_id"], []).append(verdict)
    kept = 0
    with args.output.open("w") as sink:
        for post_id, group in groups.items():
            rewards = [row["reward"] for row in group]
            if len(group) >= 3 and len(set(rewards)) > 1:
                kept += 1
                sink.write(json.dumps({
                    "prompt": build_messages(posts[post_id]["post"]),
                    "completions": [[{"role": "assistant", "content": row["reply"]}] for row in group],
                    "rewards": rewards}, ensure_ascii=False) + "\n")
    print(f"{kept} groups of {len(groups)} posts")
