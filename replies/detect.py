"""Blind detector test: a judge sees a post with a human reply and a model reply and names the AI one.

    python detect.py eval/posts.jsonl replies.jsonl report.json --judge anthropic/claude-sonnet-5.5 openai/gpt-5-mini

`fooled` is the share of posts where the judge named the human reply as the AI one: 0.5 means the judge cannot
tell them apart. `on_topic` is the share of model replies the judge says respond to the post.
"""

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent / "strategy"))
from briefs import read_jsonl  # noqa: E402
from llm import chat, map_concurrent, parse_json  # noqa: E402

DETECT_PROMPT = """Here is a post from X and two replies. One reply was written by a person, the other by an AI model.
Which reply was written by the AI?

POST: {post}

REPLY A: {a}

REPLY B: {b}

Return JSON: {{"ai": "A" or "B"}}"""
TOPIC_PROMPT = """Here is a post from X and a reply. Does the reply respond to what this post says, as opposed to
being off-topic or so generic it would fit any post?

POST: {post}

REPLY: {reply}

Return JSON: {{"on_topic": true or false}}"""


def model_is_first(post_id: str) -> bool:
    return int(hashlib.sha256(post_id.encode()).hexdigest(), 16) % 2 == 0


def judge_row(judge: str, row: dict[str, Any]) -> dict[str, Any]:
    first = model_is_first(row["id"])
    a, b = (row["reply"], row["human"]) if first else (row["human"], row["reply"])
    picked = parse_json(chat(judge, [{"role": "user", "content": DETECT_PROMPT.format(post=row["post"], a=a, b=b)}],
                             temperature=0.0, max_tokens=50, json_mode=True))["ai"]
    on_topic = parse_json(chat(judge, [{"role": "user", "content": TOPIC_PROMPT.format(**row)}],
                               temperature=0.0, max_tokens=50, json_mode=True))["on_topic"]
    return {"id": row["id"], "judge": judge, "fooled": (picked == "A") != first, "on_topic": bool(on_topic)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("posts", type=Path)
    parser.add_argument("replies", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--judge", nargs="+", required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    replies = {row["id"]: row["reply"] for row in read_jsonl(args.replies)}
    rows = [row | {"reply": replies[row["id"]]} for row in read_jsonl(args.posts)[:args.limit] if row["id"] in replies]
    report: dict[str, Any] = {"posts": len(rows)}
    for judge in args.judge:
        verdicts = [verdict for verdict in map_concurrent(lambda row: judge_row(judge, row), rows, workers=24)
                    if verdict]
        report[judge] = {"judged": len(verdicts),
                         "fooled": round(statistics.mean(verdict["fooled"] for verdict in verdicts), 4),
                         "on_topic": round(statistics.mean(verdict["on_topic"] for verdict in verdicts), 4)}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
