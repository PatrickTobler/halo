"""Deterministic checks of a strategy memo against its brief. No model is involved."""

import re
from typing import Any

from prompt import HEADERS, MAX_WORDS, render_brief
from scenarios import BANNED_CHANNELS

ACTION_LINE = re.compile(r"^[-*]\s*\$\s?([\d,]+(?:\.\d+)?)\s*([kKmM])?\s*\|\s*\S")
METRIC_LINE = re.compile(r"\bfrom\b.+\bto\b.*\d.*\bby month\s+(\d+)", re.IGNORECASE | re.DOTALL)
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
CHECKS = ["format", "length", "actions", "budget", "constraints", "competitor", "tradeoffs", "metric", "grounded"]


def split_sections(memo: str) -> dict[str, str] | None:
    """The six sections by header, or None when headers are missing, repeated, extra or out of order."""
    parts = re.split(r"^##\s*(.+?)\s*$", memo.strip(), flags=re.MULTILINE)
    names = [name.strip().rstrip(":") for name in parts[1::2]]
    if [name.lower() for name in names] != [header.lower() for header in HEADERS]:
        return None
    return dict(zip(HEADERS, (body.strip() for body in parts[2::2]), strict=True))


def bullets(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip().startswith(("-", "*"))]


def action_amounts(actions: str) -> list[float] | None:
    """Dollar amount of every action bullet, or None when a bullet does not follow "- $AMOUNT | text"."""
    amounts = []
    for line in bullets(actions):
        match = ACTION_LINE.match(line)
        if not match:
            return None
        scale = {"k": 1e3, "m": 1e6}.get((match.group(2) or "").lower(), 1.0)
        amounts.append(float(match.group(1).replace(",", "")) * scale)
    return amounts


def uses_banned_channel(actions: str, banned: list[str]) -> bool:
    text = f" {actions.lower()} "
    return any(re.search(rf"(?<![a-z]){re.escape(phrase.strip())}", text) for rule in banned
               for phrase in BANNED_CHANNELS[rule])


def numbers(text: str) -> set[str]:
    return {match.replace(",", "").rstrip(".") for match in NUMBER.findall(text)}


def check_memo(memo: str, brief: dict[str, Any]) -> dict[str, bool]:
    scenario, profile = brief["scenario"], brief["profile"]
    sections = split_sections(memo)
    if sections is None:
        return dict.fromkeys(CHECKS, False)
    amounts = action_amounts(sections["Actions"])
    metric = METRIC_LINE.search(sections["Metric"])
    claims = " ".join(sections[name] for name in ("Diagnosis", "Positioning", "Not doing"))
    # A bullet that only repeats a constraint the brief already imposes is not a choice.
    tradeoffs = [line for line in bullets(sections["Not doing"])
                 if "because" in line.lower() and not uses_banned_channel(line, scenario["banned"])]
    return {
        "format": True,
        "length": len(memo.split()) <= MAX_WORDS,
        "actions": amounts is not None and 1 <= len(amounts) <= scenario["max_actions"],
        "budget": bool(amounts) and 0 < sum(amounts) <= scenario["budget_usd"],
        "constraints": not uses_banned_channel(sections["Actions"], scenario["banned"]),
        "competitor": any(name.lower() in sections["Positioning"].lower() for name in profile["competitors"]),
        "tradeoffs": len(tradeoffs) >= 2,
        "metric": metric is not None and 1 <= int(metric.group(1)) <= scenario["months"],
        "grounded": numbers(claims) <= numbers(render_brief(brief)),
    }


def score_memo(memo: str, brief: dict[str, Any]) -> float:
    result = check_memo(memo, brief)
    return sum(result.values()) / len(result)
