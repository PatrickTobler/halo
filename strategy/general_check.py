"""General-ability check: GSM8K accuracy, to see whether fine-tuning cost the model its ordinary skills.

    python general_check.py --model MODEL --base-url "$VLLM_SERVER_URL/v1" --output report.json
"""

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Any

from briefs import read_jsonl
from llm import chat, map_concurrent

INSTRUCTION = "\n\nThink step by step, then end with a line of the form: Answer: <number>"


def answer_of(text: str) -> str | None:
    found = re.findall(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", text)
    return found[-1].replace(",", "").rstrip("0").rstrip(".") if found and "." in found[-1] else (
        found[-1].replace(",", "") if found else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--questions", type=Path, default=Path(__file__).parent / "eval" / "general.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    def run(row: dict[str, Any]) -> bool:
        reply = chat(args.model, [{"role": "user", "content": row["question"] + INSTRUCTION}], temperature=0.0,
                     max_tokens=600, base_url=args.base_url, api_key=args.api_key)
        return answer_of(reply) == row["answer"]

    results = map_concurrent(run, read_jsonl(args.questions), workers=32)
    report = {"model": args.model, "questions": len(results),
              "accuracy": round(statistics.mean(bool(result) for result in results), 4)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report) + "\n")
    print(json.dumps(report))
