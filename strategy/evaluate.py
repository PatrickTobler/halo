"""Score a model on the held-out briefs with the hard checks.

    python strategy/evaluate.py --model Qwen/Qwen3-4B-Instruct-2507 --base-url "$VLLM_SERVER_URL/v1" \
        --briefs strategy/eval/briefs.jsonl --seeds 0 1 2 --output /tmp/strategy-eval

Prints one JSON object: the share of memos that pass every check, and the pass rate of each check.
"""

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from briefs import read_jsonl
from checks import CHECKS, check_memo
from llm import chat, map_concurrent
from prompt import build_messages

TEMPERATURE = 0.7
MAX_TOKENS = 1500


def evaluate(model: str, base_url: str, api_key: str, briefs: list[dict[str, Any]], seed: int,
             workers: int) -> list[dict[str, Any]]:
    def run(brief: dict[str, Any]) -> dict[str, Any]:
        memo = chat(model, build_messages(brief), temperature=TEMPERATURE, max_tokens=MAX_TOKENS, seed=seed,
                    base_url=base_url, api_key=api_key)
        return {"brief_id": brief["id"], "seed": seed, "memo": memo, "checks": check_memo(memo, brief)}
    rows = map_concurrent(run, briefs, workers=workers)
    failed = sum(row is None for row in rows)
    if failed:
        raise RuntimeError(f"{failed} of {len(briefs)} briefs got no memo: the eval is incomplete")
    return [row for row in rows if row]


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    summary = {"all_checks": statistics.mean(all(row["checks"].values()) for row in rows),
               "mean_score": statistics.mean(sum(row["checks"].values()) / len(row["checks"]) for row in rows)}
    summary |= {name: statistics.mean(row["checks"][name] for row in rows) for name in ["json", *CHECKS]}
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--briefs", type=Path, default=Path(__file__).parent / "eval" / "briefs.jsonl")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    briefs = read_jsonl(args.briefs)[:args.limit]
    per_seed = {}
    for seed in args.seeds:
        rows = evaluate(args.model, args.base_url, args.api_key, briefs, seed, args.workers)
        per_seed[seed] = summarize(rows)
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / f"memos-seed{seed}.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    keys = next(iter(per_seed.values()))
    report = {"model": args.model, "briefs": len(briefs), "seeds": args.seeds,
              "mean": {key: round(statistics.mean(run[key] for run in per_seed.values()), 4) for key in keys},
              "per_seed_all_checks": {seed: round(run["all_checks"], 4) for seed, run in per_seed.items()}}
    print(json.dumps(report, indent=2))
    if args.output:
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
