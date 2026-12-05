"""The owner's side of a brief: a goal and what the business has, seeded by domain and index."""

import hashlib
from dataclasses import asdict, dataclass
from typing import Any

GOALS = ["More sales", "More leads", "Brand awareness", "Launch something"]


@dataclass(frozen=True)
class Scenario:
    goal: str
    mailing_list: bool
    no_ads: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_scenario(domain: str, model: str, index: int) -> Scenario:
    seed = hashlib.sha256(f"{domain}#{index}".encode()).digest()
    start = hashlib.sha256(domain.encode()).digest()[0]
    return Scenario(goal=GOALS[(start + index) % len(GOALS)], mailing_list=seed[1] % 2 == 0, no_ads=seed[2] % 5 == 0)
