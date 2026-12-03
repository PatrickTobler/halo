"""Seeded marketing scenarios: goal, budget, timeframe, team and constraints for a company profile."""

import hashlib
import random
from dataclasses import asdict, dataclass

GOALS: dict[str, list[str]] = {
    "b2b": [
        "Increase qualified pipeline from mid-market companies",
        "Win the first 50 customers in a new vertical",
        "Raise trial-to-paid conversion",
        "Take share from the category leader",
        "Launch in the German-speaking market",
        "Grow expansion revenue from existing accounts",
    ],
    "b2c": [
        "Grow first-time buyers",
        "Raise repeat purchase rate",
        "Launch in the German-speaking market",
        "Take share from the category leader",
        "Raise conversion from free to paid",
        "Win a younger customer group without losing the current one",
    ],
}
BUDGETS_USD = [15_000, 40_000, 90_000, 250_000, 600_000]
MONTHS = [3, 6, 12]
MAX_ACTIONS = [2, 3, 4]

# A banned channel and the phrases that count as using it in the Actions section.
BANNED_CHANNELS: dict[str, list[str]] = {
    "No paid social ads": ["paid social", "facebook ad", "instagram ad", "tiktok ad", "linkedin ad", "meta ad",
                           "social ads", "sponsored post"],
    "No search ads": ["search ad", "google ads", "ppc", "paid search", "sem campaign", "adwords"],
    "No influencer or creator deals": ["influencer", "creator partnership", "creator deal", "brand ambassador"],
    "No events or trade shows": ["trade show", "conference", "booth", "event sponsorship", "meetup", "roadshow"],
    "No cold outbound": ["cold email", "cold call", "cold outbound", "outbound sequence", "sdr"],
    "No discounts or price cuts": ["discount", "coupon", "price cut", "% off", "promo code", "free month"],
    "No TV, radio or outdoor": ["tv ", "television", "radio", "billboard", "outdoor ad", "out-of-home"],
}


@dataclass(frozen=True)
class Scenario:
    goal: str
    budget_usd: int
    months: int
    max_actions: int
    banned: list[str]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def build_scenario(domain: str, model: str, index: int) -> Scenario:
    """The scenario for a company is a pure function of its domain and the scenario index."""
    seed = int(hashlib.sha256(f"{domain}:{index}".encode()).hexdigest()[:12], 16)
    rng = random.Random(seed)
    goals = GOALS["b2b" if model == "b2b" else "b2c"] if model in GOALS else GOALS["b2b"] + GOALS["b2c"]
    channels = sorted(rule for rule in BANNED_CHANNELS if not (model == "b2c" and rule == "No cold outbound"))
    return Scenario(
        goal=rng.choice(sorted(set(goals))),
        budget_usd=rng.choice(BUDGETS_USD),
        months=rng.choice(MONTHS),
        max_actions=rng.choice(MAX_ACTIONS),
        banned=sorted(rng.sample(channels, k=rng.choice([1, 2, 2, 3]))),
    )
