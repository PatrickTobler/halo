"""Drop eval posts that share text with the training data.

    python dedupe_eval.py eval/posts.jsonl data/pairs.jsonl

The source set lists some replies under several posts, so a split by post can leave an eval reply in the training
pairs. An eval row is dropped when its post or its human reply shares half or more of its four-word runs with any
training post or reply.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "strategy"))
from briefs import read_jsonl  # noqa: E402

RUN = 4
MAX_SHARED = 0.5


def runs(text: str) -> set[str]:
    words = re.sub(r"[^a-z0-9 ]", "", text.lower()).split()
    return {" ".join(words[start:start + RUN]) for start in range(max(1, len(words) - RUN + 1))}


def shared(text: str, index: dict[str, set[int]]) -> float:
    mine = runs(text)
    hits: dict[int, int] = {}
    for run in mine:
        for owner in index.get(run, ()):
            hits[owner] = hits.get(owner, 0) + 1
    return max(hits.values(), default=0) / len(mine)


if __name__ == "__main__":
    posts_path, pairs_path = Path(sys.argv[1]), Path(sys.argv[2])
    index: dict[str, set[int]] = {}
    training = [text for row in read_jsonl(pairs_path) if row["split"] == "train" for text in (row["post"], row["reply"])]
    for owner, text in enumerate(training):
        for run in runs(text):
            index.setdefault(run, set()).add(owner)
    rows = read_jsonl(posts_path)
    kept = [row for row in rows if max(shared(row["post"], index), shared(row["human"], index)) < MAX_SHARED]
    posts_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept))
    print(f"{len(kept)} of {len(rows)} eval posts kept")
