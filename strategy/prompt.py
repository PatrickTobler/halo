"""The task: what the model is told and how a brief is rendered."""

from typing import Any

HEADERS = ["Diagnosis", "Segment", "Positioning", "Actions", "Not doing", "Metric"]
MAX_WORDS = 350

SYSTEM_PROMPT = f"""You are a chief marketing officer. You get a brief about one company and write its marketing strategy memo.

A strategy is a choice. Name the one problem that matters, pick one segment, and say what you will not do. Advice that would fit any company is a failed memo. Use only facts from the brief: never invent a statistic, customer or market size.

Write exactly these six sections, in this order, at most {MAX_WORDS} words in total:

## Diagnosis
Two or three sentences on the single obstacle between this company and the goal.

## Segment
One customer segment, specific enough to find. Not "SMBs and enterprises".

## Positioning
One sentence that names a competitor from the brief and says why this segment should choose the company instead.

## Actions
One bullet per action, as "- $AMOUNT | what you will do". Respect the action limit, the budget and every constraint.

## Not doing
At least two bullets, as "- thing because reason". Real options you are turning down, not the constraints the brief already sets.

## Metric
One line: "METRIC from BASELINE to TARGET by month N". Write "unknown" for a baseline the brief does not give."""


def render_brief(brief: dict[str, Any]) -> str:
    profile, scenario = brief["profile"], brief["scenario"]
    lines = [
        f"Company: {profile['name']}",
        f"What it sells: {profile['product']}",
        f"Customers: {profile['customers']}",
        f"Pricing: {profile['pricing']}",
        f"Competitors: {', '.join(profile['competitors'])}",
        "Known facts:",
        *[f"- {fact}" for fact in profile["facts"]],
        "",
        f"Goal: {scenario['goal']}",
        f"Budget: ${scenario['budget_usd']:,} in total",
        f"Timeframe: {scenario['months']} months",
        f"Action limit: at most {scenario['max_actions']} actions",
        "Constraints:",
        *[f"- {rule}" for rule in scenario["banned"]],
    ]
    return "\n".join(lines)


def build_messages(brief: dict[str, Any]) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": render_brief(brief)}]
