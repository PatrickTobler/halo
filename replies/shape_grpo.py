"""Shape judge rewards so RL does not collapse into short stock replies.

    python shape_grpo.py data/grpo.jsonl data/grpo-shaped.jsonl

A reply under MIN_WORDS words keeps SHORT_FACTOR of its reward; a reply whose first two words open more than
COMMON_SHARE of all replies keeps STOCK_FACTOR. Groups left with one reward value are dropped.
"""

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "strategy"))
from briefs import read_jsonl  # noqa: E402

MIN_WORDS = 9
SHORT_FACTOR = 0.3
COMMON_SHARE = 0.015
STOCK_FACTOR = 0.5


def opening(reply: str) -> str:
    return " ".join(reply.lower().replace("’", "'").split()[:2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    rows = read_jsonl(args.source)
    replies = [completion[0]["content"] for row in rows for completion in row["completions"]]
    openings = collections.Counter(map(opening, replies))
    stock = {start for start, count in openings.items() if count > COMMON_SHARE * len(replies)}
    kept = 0
    with args.output.open("w") as sink:
        for row in rows:
            rewards = []
            for completion, reward in zip(row["completions"], row["rewards"], strict=True):
                reply = completion[0]["content"]
                reward *= SHORT_FACTOR if len(reply.split()) < MIN_WORDS else 1.0
                reward *= STOCK_FACTOR if opening(reply) in stock else 1.0
                rewards.append(round(reward, 3))
            if len(set(rewards)) > 1:
                kept += 1
                sink.write(json.dumps(row | {"rewards": rewards}, ensure_ascii=False) + "\n")
    print(f"{kept} of {len(rows)} groups kept; stock openings: {sorted(stock)}")
