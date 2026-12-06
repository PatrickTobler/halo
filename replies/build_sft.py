"""Write the SFT rows and the eval posts from the screened pairs.

    python build_sft.py data/pairs.jsonl data/sft.jsonl eval/posts.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "strategy"))
from briefs import read_jsonl  # noqa: E402
from task import build_messages  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pairs", type=Path)
    parser.add_argument("sft", type=Path)
    parser.add_argument("eval", type=Path)
    args = parser.parse_args()

    rows = read_jsonl(args.pairs)
    train = [{"messages": build_messages(row["post"]) + [{"role": "assistant", "content": row["reply"]}]}
             for row in rows if row["split"] == "train"]
    args.sft.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in train))
    posts: dict[str, dict[str, str]] = {}
    for row in rows:
        if row["split"] == "eval":
            posts.setdefault(row["post"], {"id": f"post-{len(posts)}", "post": row["post"], "human": row["reply"],
                                           "topic": row["topic"]})
    args.eval.parent.mkdir(exist_ok=True)
    args.eval.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in posts.values()))
    print(f"{len(train)} training rows, {len(posts)} eval posts")
