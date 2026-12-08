"""Score the model that a vLLM server serves on the blind detector test.

    VLLM_SERVER_URL=http://localhost:8000 OPENROUTER_API_KEY=... python replies/evaluate.py

For each seed the model writes one reply to each of the held-out posts. Three judge models then see each post
with the real human reply and the model reply and name the AI one. `fooled` is the share of posts where a judge
names the human reply: real replies score about 0.5. The headline is the mean of `fooled` over judges and seeds.
The judges run on OpenRouter, so the command needs OPENROUTER_API_KEY; --no-judge writes the replies only.
"""

import argparse
import json
import os
import statistics
import sys
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent / "strategy"))
from briefs import read_jsonl  # noqa: E402
from llm import chat, map_concurrent  # noqa: E402
from detect import judge_row  # noqa: E402
from task import build_messages  # noqa: E402

JUDGES = ["google/gemini-3.8-flash", "openai/gpt-5-mini", "anthropic/claude-sonnet-5.5"]
TEMPERATURE = 0.8
MAX_TOKENS = 120


def server_url() -> str:
    url = os.environ["VLLM_SERVER_URL"].rstrip("/")
    return url if url.endswith("/v1") else f"{url}/v1"


def served_model(base_url: str) -> str:
    with urllib.request.urlopen(f"{base_url}/models", timeout=30) as response:
        return json.load(response)["data"][0]["id"]


def write_replies(model: str, base_url: str, posts: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    def run(post: dict[str, Any]) -> dict[str, Any]:
        reply = chat(model, build_messages(post["post"]), temperature=TEMPERATURE, max_tokens=MAX_TOKENS, seed=seed,
                     base_url=base_url, api_key="EMPTY")
        return post | {"seed": seed, "reply": reply.strip()}
    rows = map_concurrent(run, posts, workers=32)
    if any(row is None for row in rows):
        raise RuntimeError("some posts got no reply: the eval is incomplete")
    return rows


def judge_replies(rows: list[dict[str, Any]], judges: list[str]) -> list[dict[str, Any]]:
    jobs = [(judge, row) for judge in judges for row in rows]
    return [verdict for verdict in map_concurrent(lambda job: judge_row(*job), jobs, workers=24) if verdict]


def mean(values: list[float]) -> float:
    return round(statistics.mean(values), 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--posts", type=Path, default=Path(__file__).parent / "eval" / "posts.jsonl")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--judges", nargs="+", default=JUDGES)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    base_url = args.base_url or server_url()
    model = args.model or served_model(base_url)
    posts = read_jsonl(args.posts)[:args.limit]
    report: dict[str, Any] = {"model": model, "posts": len(posts), "seeds": args.seeds, "per_seed": {}}
    for seed in args.seeds:
        rows = write_replies(model, base_url, posts, seed)
        summary: dict[str, Any] = {"mean_words": mean([len(row["reply"].split()) for row in rows])}
        verdicts = [] if args.no_judge else judge_replies(rows, args.judges)
        for judge in args.judges if verdicts else []:
            mine = [verdict for verdict in verdicts if verdict["judge"] == judge]
            summary[judge] = {"judged": len(mine), "fooled": mean([verdict["fooled"] for verdict in mine]),
                              "on_topic": mean([verdict["on_topic"] for verdict in mine])}
        if verdicts:
            summary["fooled"] = mean([summary[judge]["fooled"] for judge in args.judges])
            summary["on_topic"] = mean([summary[judge]["on_topic"] for judge in args.judges])
        report["per_seed"][seed] = summary
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / f"replies-seed{seed}.jsonl").write_text(
                "".join(json.dumps({key: row[key] for key in ("id", "seed", "reply")}, ensure_ascii=False) + "\n"
                        for row in rows))
            (args.output / f"verdicts-seed{seed}.jsonl").write_text(
                "".join(json.dumps(verdict) + "\n" for verdict in verdicts))
    runs = list(report["per_seed"].values())
    report["mean"] = {key: mean([run[key] for run in runs]) for key in ("fooled", "on_topic", "mean_words")
                      if key in runs[0]}
    print(json.dumps(report, indent=2))
    if args.output:
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
