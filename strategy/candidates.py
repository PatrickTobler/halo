"""Sample candidate memos for briefs from several models and score them with the hard checks.

    python candidates.py data/briefs.jsonl data/candidates.jsonl --split train --models a/b c/d --samples 1
"""

import argparse
import json
from pathlib import Path
from typing import Any

from briefs import read_jsonl
from checks import check_memo
from llm import chat, map_concurrent
from prompt import build_messages


def sample(job: tuple[dict[str, Any], str, int]) -> dict[str, Any]:
    brief, model, index = job
    memo = chat(model, build_messages(brief), temperature=0.9, max_tokens=2500, seed=index)
    return {"brief_id": brief["id"], "model": model, "sample": index, "memo": memo,
            "checks": check_memo(memo, brief)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("briefs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    briefs = [brief for brief in read_jsonl(args.briefs) if brief["split"] == args.split][:args.limit]
    done = {(row["brief_id"], row["model"], row["sample"]) for row in read_jsonl(args.output)}
    jobs = [(brief, model, index) for brief in briefs for model in args.models for index in range(args.samples)
            if (brief["id"], model, index) not in done]
    with args.output.open("a") as sink:
        for start in range(0, len(jobs), 96):
            for row in map_concurrent(sample, jobs[start:start + 96], workers=48):
                if row:
                    sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            print(f"{min(start + 96, len(jobs))}/{len(jobs)}", flush=True)
