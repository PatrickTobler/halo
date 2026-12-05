"""Build briefs from real company sites: scrape with Firecrawl, extract a profile, attach seeded scenarios.

    python briefs.py profiles companies.txt data/profiles.jsonl
    python briefs.py briefs data/profiles.jsonl data/briefs.jsonl --per-company 5
"""

import argparse
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from checks import numbers
from llm import chat, map_concurrent, parse_json
from scenarios import build_scenario

PROFILE_MODEL = os.environ.get("STRATEGY_PROFILE_MODEL", "anthropic/claude-haiku-5.5")
PAGE_CHARS = 12_000
SCRAPE_WORKERS = 4
SCRAPE_INTERVAL_SECONDS = float(os.environ.get("STRATEGY_SCRAPE_INTERVAL", "6.5"))
scrape_slot = threading.Lock()
EVAL_BUCKETS = 7  # one domain in seven is held out for the eval

PROFILE_PROMPT = """Below is the homepage of a company, as markdown. Extract a marketing profile as JSON with exactly these keys:

"name": the company or product name.
"model": "b2b" or "b2c".
"product": one sentence on what it sells, in plain words.
"customers": one sentence on who buys it, as the page describes them.
"pricing": the pricing as the page states it, or "not stated on the site".
"competitors": three to five real competing companies or products. Use your own knowledge of the market.
"facts": four to eight complete sentences a marketer could use, copied or closely paraphrased from the page: named customers, usage numbers, prices, product capabilities, claims. Skip navigation labels, cookie text and shipping thresholds. Every number must appear on the page.

Use only the page for everything except "competitors". Reply with the JSON object only.

PAGE:
"""


def scrape(domain: str) -> str:
    request = urllib.request.Request(
        "https://api.firecrawl.dev/v2/scrape",
        json.dumps({"url": f"https://{domain}", "formats": ["markdown"], "onlyMainContent": True}).encode(),
        {"content-type": "application/json", "authorization": f"Bearer {os.environ['FIRECRAWL_API_KEY']}"})
    for _ in range(6):
        with scrape_slot:  # the free plan counts refused requests too, so requests go out one at a time, paced
            time.sleep(SCRAPE_INTERVAL_SECONDS)
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    return json.load(response)["data"]["markdown"]
            except urllib.error.HTTPError as error:
                if error.code != 429:
                    raise
                time.sleep(float(error.headers.get("retry-after", 30)) + 1)
    raise RuntimeError(f"{domain}: rate limited")


def build_profile(domain: str) -> dict[str, Any]:
    page = scrape(domain)[:PAGE_CHARS]
    if len(page) < 800:
        raise ValueError(f"{domain}: page too short to profile")
    profile = parse_json(chat(PROFILE_MODEL, [{"role": "user", "content": PROFILE_PROMPT + page}],
                              temperature=0.0, max_tokens=900, json_mode=True))
    page_numbers = numbers(page)
    profile["facts"] = [fact for fact in profile["facts"] if numbers(fact) <= page_numbers]
    if len(profile["facts"]) < 3 or len(profile["competitors"]) < 2:
        raise ValueError(f"{domain}: too little grounded material")
    return {"domain": domain, "profile": profile, "page_sha256": hashlib.sha256(page.encode()).hexdigest()}


def split_of(domain: str) -> str:
    return "eval" if int(hashlib.sha256(domain.encode()).hexdigest(), 16) % EVAL_BUCKETS == 0 else "train"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def write_profiles(companies: Path, output: Path) -> None:
    done = {row["domain"] for row in read_jsonl(output)}
    todo = [line.split(",")[0].strip() for line in companies.read_text().splitlines()
            if line.strip() and not line.startswith("#")]
    todo = [domain for domain in dict.fromkeys(todo) if domain not in done]
    with output.open("a") as sink:
        for start in range(0, len(todo), 16):
            for row in map_concurrent(build_profile, todo[start:start + 16], workers=SCRAPE_WORKERS):
                if row:
                    sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            print(f"{min(start + 16, len(todo))}/{len(todo)}", flush=True)


def write_briefs(profiles: Path, output: Path, per_company: int) -> None:
    with output.open("w") as sink:
        for row in read_jsonl(profiles):
            for index in range(per_company):
                scenario = build_scenario(row["domain"], row["profile"]["model"], index)
                sink.write(json.dumps({
                    "id": f"{row['domain']}#{index}", "domain": row["domain"], "split": split_of(row["domain"]),
                    "profile": row["profile"], "scenario": scenario.as_dict()}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["profiles", "briefs"])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-company", type=int, default=5)
    args = parser.parse_args()
    if args.command == "profiles":
        write_profiles(args.source, args.output)
    else:
        write_briefs(args.source, args.output, args.per_company)
