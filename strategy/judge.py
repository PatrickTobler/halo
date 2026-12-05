"""Blind comparison: a judge reads two strategies for the same brief, unlabeled and in random order, and picks one.

    python judge.py eval/briefs.jsonl BASE/memos-seed0.jsonl TUNED/memos-seed0.jsonl out.jsonl --judge anthropic/claude-sonnet-5.5
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from briefs import read_jsonl
from llm import chat, map_concurrent, parse_json
from prompt import parse_strategy, render_brief

JUDGE_PROMPT = """You are a senior marketer advising a founder. Below are the research on a business, the founder's goal, and two marketing strategies for it, A and B, as JSON.

Judge the strategy itself, not the formatting: which one should the founder run this month? A better strategy
- picks one buyer specific enough to picture, and a reason to choose the business that this buyer would care about;
- is specific to this business, so that it could not be handed to a different company unchanged;
- uses only facts from the research, and invents no offers, customers, numbers or results;
- has parts that fit together: the barrier explains the content mix, and the steps lead the buyer to the offer;
- offers alternatives that are real choices.

Answer with JSON only: {"reason": one sentence, "winner": "A", "B" or "tie"}."""


def judge(job: tuple[dict[str, Any], str, str, str]) -> dict[str, Any] | None:
    brief, first, second, model = job
    flipped = hashlib.sha256(f"{brief['id']}|{model}".encode()).digest()[0] % 2 == 1
    a, b = (second, first) if flipped else (first, second)
    if parse_strategy(a) is None or parse_strategy(b) is None:
        return None
    text = f"{render_brief(brief)}\n\nStrategy A:\n{a}\n\nStrategy B:\n{b}"
    verdict = parse_json(chat(model, [{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": text}],
                              temperature=0.0, max_tokens=300, json_mode=True))
    winner = {"A": "second" if flipped else "first", "B": "first" if flipped else "second"}.get(verdict["winner"], "tie")
    return {"brief_id": brief["id"], "judge": model, "winner": winner, "reason": verdict["reason"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("briefs", type=Path)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--judge", nargs="+", required=True)
    args = parser.parse_args()

    first = {row["brief_id"]: row["memo"] for row in read_jsonl(args.first)}
    second = {row["brief_id"]: row["memo"] for row in read_jsonl(args.second)}
    jobs = [(brief, first[brief["id"]], second[brief["id"]], model) for brief in read_jsonl(args.briefs)
            for model in args.judge if brief["id"] in first and brief["id"] in second]
    rows = [row for row in map_concurrent(judge, jobs, workers=24) if row]
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    for model in args.judge:
        wins = [row["winner"] for row in rows if row["judge"] == model]
        print(model, {side: wins.count(side) for side in ("first", "second", "tie")}, "of", len(wins))
