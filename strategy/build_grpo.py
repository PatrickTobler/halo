"""Build the offline GRPO set: one row per brief with several strategies and a reward for each.

A reward is the share of hard checks passed, plus 1 when all pass.

    python build_grpo.py data/train_briefs.jsonl data/grpo.jsonl SAMPLES.jsonl ... CANDIDATES.jsonl ...
"""

import argparse
import json
from pathlib import Path

from briefs import read_jsonl
from checks import check_memo
from prompt import build_messages

MIN_GROUP, MAX_GROUP = 4, 10


def reward(memo: str, brief: dict) -> float:
    checks = check_memo(memo, brief)
    return round(sum(checks.values()) / len(checks) + all(checks.values()), 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("briefs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()

    briefs = {brief["id"]: brief for brief in read_jsonl(args.briefs)}
    groups: dict[str, dict[str, float]] = {}
    for source in args.sources:
        for row in read_jsonl(source):
            memos = groups.setdefault(row["brief_id"], {})
            if row["memo"] and len(memos) < MAX_GROUP:
                memos.setdefault(row["memo"], reward(row["memo"], briefs[row["brief_id"]]))
    kept = 0
    with args.output.open("w") as sink:
        for brief_id, memos in groups.items():
            if len(memos) < MIN_GROUP or len(set(memos.values())) == 1:
                continue
            kept += 1
            sink.write(json.dumps({
                "brief_id": brief_id, "prompt": build_messages(briefs[brief_id]),
                "completions": [[{"role": "assistant", "content": memo}] for memo in memos],
                "rewards": list(memos.values())}, ensure_ascii=False) + "\n")
    print(f"{kept} groups of {len(groups)} briefs")
