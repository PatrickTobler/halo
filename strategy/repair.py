"""Send a refused strategy back with the review's problems, as the CMO agent's save_strategy does, and keep the fix.

    python repair.py data/train_briefs.jsonl data/candidates.jsonl data/repairs.jsonl --model anthropic/claude-haiku-5.5
"""

import argparse
import json
from pathlib import Path
from typing import Any

from briefs import read_jsonl
from checks import check_memo, over_limit
from llm import chat, map_concurrent
from prompt import build_messages, parse_strategy

PROBLEMS = {
    "json": "The answer is not one JSON object.",
    "shape": "A key is missing or holds a value that is not allowed: exactly two alternatives, two to four mix approaches "
             "from the list, three to five pillars, at most three objections, four places and three proof points, "
             "two to five questions, barrier.kind one of the four.",
    "shares": "The mix shares and the pillar shares must each be whole numbers of at least 5 that add up to 100, "
              "with no approach or pillar twice.",
    "funnel": "The funnel needs exactly awareness, interest, desire, action in this order; goal at most 10 words, metric "
              'at most 5, cusoDoes at most 20 starting with "I", youDo at most 20 starting with "You" or "".',
    "barrier_mix": "The mix does not fit the barrier, or promotional is above 20.",
    "core_offer": "ladder.core.what must name the product itself: a trial, demo, call, sample, audit or discount goes in entry.",
    "competitor": "why must name a competitor from the Brand Brain.",
    "grounded": "The offer, ladder, positioning or a why holds a number the Brand Brain does not: remove it.",
    "plain_words": "Marketing terms the owner would have to look up (convert, conversion, engagement, impressions, "
                   "awareness, leads, nurture, funnel, cadence, qualified, thought leadership and the like): say it plainly.",
    "questions": "Every question is a yes/no question of at most 15 words, never about ads and never asking whether the "
                 "owner can share, count, track or tell something.",
    "ads": 'ads.monthly must be 0 and no other field may mention ads; "suggest" is present with a channel and an amount '
           "unless the owner never pays for ads, and absent then.",
    "alternatives": "The two alternatives must be different strategies, not rewordings of idea.sentence.",
}


def problems(memo: str, brief: dict[str, Any]) -> list[str]:
    checks, strategy = check_memo(memo, brief), parse_strategy(memo)
    found = [PROBLEMS[name] for name, passed in checks.items() if not passed and name != "limits"]
    if strategy and not checks["limits"]:
        try:
            found.append("Over the word limit: " + "; ".join(over_limit(strategy)) + ".")
        except (KeyError, TypeError):
            pass
    return found


def repair(job: tuple[dict[str, Any], dict[str, Any], str]) -> dict[str, Any]:
    brief, candidate, model = job
    refusal = "The strategy review refused it:\n" + "\n".join(f"- {problem}" for problem in problems(candidate["memo"], brief)) \
        + "\nFix these and change nothing else. Answer with the whole corrected JSON object."
    messages = build_messages(brief) + [{"role": "assistant", "content": candidate["memo"]}, {"role": "user", "content": refusal}]
    memo = chat(model, messages, temperature=0.3, max_tokens=2500, seed=0)
    return {"brief_id": brief["id"], "model": f"{model}+repair", "sample": 0, "repaired_from": candidate["model"],
            "memo": memo, "checks": check_memo(memo, brief)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("briefs", type=Path)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    best: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(args.candidates):
        if row["checks"]["json"] and sum(row["checks"].values()) > sum(best.get(row["brief_id"], row)["checks"].values()) - (row["brief_id"] not in best):
            best[row["brief_id"]] = row
    done = {row["brief_id"] for row in read_jsonl(args.output)}
    jobs = [(brief, best[brief["id"]], args.model) for brief in read_jsonl(args.briefs)
            if brief["id"] in best and brief["id"] not in done and not all(best[brief["id"]]["checks"].values())]
    with args.output.open("a") as sink:
        for start in range(0, len(jobs), 64):
            for row in map_concurrent(repair, jobs[start:start + 64], workers=32):
                if row:
                    sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            print(f"{min(start + 64, len(jobs))}/{len(jobs)}", flush=True)
