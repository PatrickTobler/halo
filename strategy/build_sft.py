"""Build the SFT set: for each training brief, the strategies that pass every hard check, as chat rows.

    python build_sft.py data/train_briefs.jsonl data/sft.jsonl data/candidates.jsonl data/repairs.jsonl
"""

import argparse
import json
from pathlib import Path

from briefs import read_jsonl
from checks import check_memo
from prompt import build_messages, parse_strategy

KEYS = ["idea", "alternatives", "why", "positioning", "barrier", "mix", "pillars", "focus", "offer", "ladder", "funnel",
        "ads", "questions"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("briefs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    parser.add_argument("--per-brief", type=int, default=2)
    args = parser.parse_args()

    briefs = {brief["id"]: brief for brief in read_jsonl(args.briefs)}
    kept: dict[str, list[str]] = {}
    for source in args.candidates:
        for row in read_jsonl(source):
            strategy = parse_strategy(row["memo"])
            if strategy is None or not all(row["checks"].values()):
                continue
            answer = json.dumps({key: strategy[key] for key in KEYS}, ensure_ascii=False)
            answers = kept.setdefault(row["brief_id"], [])
            if len(answers) < args.per_brief and answer not in answers and all(check_memo(answer, briefs[row["brief_id"]]).values()):
                answers.append(answer)
    with args.output.open("w") as sink:
        for brief_id, answers in kept.items():
            for answer in answers:
                messages = build_messages(briefs[brief_id]) + [{"role": "assistant", "content": answer}]
                sink.write(json.dumps({"brief_id": brief_id, "messages": messages}, ensure_ascii=False) + "\n")
    print(f"{sum(map(len, kept.values()))} rows for {len(kept)} of {len(briefs)} briefs")
