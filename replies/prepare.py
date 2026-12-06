"""Turn the public tweet/reply pairs into clean (post, human reply) rows.

    python prepare.py candidates RAW.json data/candidates.jsonl
    python prepare.py screen data/candidates.jsonl data/pairs.jsonl

`candidates` applies cheap text rules. `screen` asks a model, ten pairs per call, which replies really answer
their post, in English, without abuse. Posts are split train/eval by hash, so no post is in both.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent / "strategy"))
from briefs import read_jsonl  # noqa: E402
from llm import chat, map_concurrent, parse_json  # noqa: E402

SKIPPED_TOPICS = {"Vaccine", "COVID-19", "Ukraine", "Queen Elizabeth"}
MIN_LIKES = 2
PER_POST = 3
EVAL_BUCKETS = 10
SCREEN_MODEL = "anthropic/claude-haiku-5.5"
BATCH = 10
LINK_OR_MENTION = re.compile(r"https?://|www\.|@\w|#\w+\s+#\w+")
SCREEN_PROMPT = """Below are posts from X, each with one reply. For each pair decide whether to keep it.
Keep a pair only if all of this holds:
- the post and the reply are in English
- the reply clearly responds to that post (not a stray tweet on the same topic)
- the reply is understandable without a picture, video or earlier thread
- neither text is abusive, hateful, sexual, a scam or a giveaway
Return JSON: {"keep": [numbers of the pairs to keep]}

"""


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("&amp;", "&").replace("&gt;", ">").replace("&lt;", "<")).strip()


def readable(text: str, low: int, high: int) -> bool:
    letters = sum(char.isascii() and char.isalpha() for char in text)
    return (low <= len(text) <= high and letters >= 0.7 * len(text.replace(" ", "")) and not text.isupper()
            and not LINK_OR_MENTION.search(text))


def split_of(post: str) -> str:
    return "eval" if int(hashlib.sha256(post.encode()).hexdigest(), 16) % EVAL_BUCKETS == 0 else "train"


def write_candidates(raw: Path, output: Path) -> None:
    per_post: dict[str, list[dict[str, Any]]] = {}
    for row in sorted(read_jsonl(raw), key=lambda row: -row["reply_likes"]):
        post, reply = clean(row["main_tweet"]), clean(row["reply"])
        if (row["keyword"] in SKIPPED_TOPICS or row["reply_likes"] < MIN_LIKES or not readable(post, 40, 280)
                or not readable(reply, 20, 240) or len(reply.split()) < 4 or post == reply):
            continue
        kept = per_post.setdefault(post, [])
        if len(kept) < PER_POST and reply not in [item["reply"] for item in kept]:
            kept.append({"post": post, "reply": reply, "likes": row["reply_likes"], "topic": row["keyword"],
                         "split": split_of(post)})
    rows = [row for kept in per_post.values() for row in kept]
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print(f"{len(rows)} candidate pairs over {len(per_post)} posts")


def screen(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    listing = "\n\n".join(f"{index}. POST: {row['post']}\n   REPLY: {row['reply']}" for index, row in enumerate(batch))
    answer = parse_json(chat(SCREEN_MODEL, [{"role": "user", "content": SCREEN_PROMPT + listing}],
                             temperature=0.0, max_tokens=200, json_mode=True))
    return [batch[index] for index in answer["keep"] if 0 <= index < len(batch)]


def write_pairs(candidates: Path, output: Path) -> None:
    rows = read_jsonl(candidates)
    batches = [rows[start:start + BATCH] for start in range(0, len(rows), BATCH)]
    kept = [row for batch in map_concurrent(screen, batches, workers=24) if batch for row in batch]
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept))
    print(f"{len(kept)} of {len(rows)} pairs kept, {sum(row['split'] == 'eval' for row in kept)} in eval")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["candidates", "screen"])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    (write_candidates if args.command == "candidates" else write_pairs)(args.source, args.output)
