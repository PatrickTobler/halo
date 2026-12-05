"""Hard checks on a strategy: plain code, no model.

Each one is a rule the CMO agent's own strategy review enforces
(masumi-network/sokosumi, apps/core/src/services/cmo-plan-review.service.ts and
packages/utils/src/cmo-plain-words.ts, MIT).
"""

import re
from collections.abc import Callable, Iterator
from typing import Any

from prompt import AD_CHANNELS, APPROACHES, BARRIERS, STAGES, parse_strategy, render_brief

Strategy = dict[str, Any]

MIX_FOR_BARRIER = {
    "awareness": {"thought-leadership", "entertainment", "research-led"},
    "understanding": {"educational", "product-led"},
    "trust": {"social-proof", "people-led"},
    "switching": {"product-led", "social-proof"},
}
MAX_PROMOTIONAL = 20
NOT_A_CORE_OFFER = re.compile(r"\b(trial|demo|call|discount|sample|audit|free|% off)\b", re.I)
JARGON = re.compile(
    r"\b(impressions|engagements?( rate)?|CTR|click-?through|conver(sions?|t(s|ed|ing)?)|qualified|funnel|cadence|ICP|SERP"
    r"|KPIs?|touchpoints?|(top|middle|bottom)[- ]of[- ](the[- ])?funnel|TOFU|MOFU|BOFU|nurtur(e|es|ed|ing)|activation"
    r"|attribution|re-?target(ing|ed)?|UGC|CTAs?|thought leadership|value proposition|awareness|omnichannel"
    r"|(new|more|warm|cold|inbound|sales|get|generate|capture|convert) leads)\b", re.I)
YES_NO_OPENING = re.compile(r"^(do|does|did|is|are|was|were|can|could|will|would|have|has|should)\b", re.I)
ASKS_FOR_NOTHING = re.compile(r"\b(can|could|do|would) you (share|count|track|tell|say|provide|know|measure)\b", re.I)
ABOUT_ADS = re.compile(r"\b(ads?|advertis\w+)\b", re.I)
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
WORD = re.compile(r"[a-z0-9]+")


def numbers(text: str) -> set[str]:
    return {match.replace(",", "").rstrip(".") for match in NUMBER.findall(text)}


def words(text: str) -> int:
    return len(text.split())


def within(text: Any, limit: int) -> bool:
    return isinstance(text, str) and 0 < words(text) <= limit


def texts(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from texts(item)
    elif isinstance(value, list):
        for item in value:
            yield from texts(item)


def owner_reads(strategy: Strategy) -> list[str]:
    """Every free text the owner reads: no enum values, shares or questions."""
    rest = {key: value for key, value in strategy.items() if key not in ("questions", "barrier", "mix", "funnel", "ads")}
    found = list(texts(rest)) + [strategy["barrier"]["text"], strategy["ads"]["without"]]
    found += [item["why"] for item in strategy["mix"]]
    found += [stage[key] for stage in strategy["funnel"] for key in ("goal", "cusoDoes", "youDo", "metric")]
    return found


def check_shape(strategy: Strategy, brief: dict[str, Any]) -> bool:
    return (strategy["barrier"]["kind"] in BARRIERS
            and all(item["approach"] in APPROACHES for item in strategy["mix"])
            and len(strategy["alternatives"]) == 2
            and 2 <= len(strategy["mix"]) <= 4 and 3 <= len(strategy["pillars"]) <= 5
            and all(isinstance(items, list) and len(items) <= most for items, most in (
                (strategy["focus"]["objections"], 3), (strategy["focus"]["where"], 4), (strategy["offer"]["proof"], 3)))
            and 2 <= len(strategy["questions"]) <= 5)


def over_limit(strategy: Strategy) -> list[str]:
    """The fields that are empty or over their word limit, as the owner would be told."""
    idea, focus, offer, ladder = strategy["idea"], strategy["focus"], strategy["offer"], strategy["ladder"]
    limits = {
        "idea.who, position, attract and offer (10 words each)":
            all(within(idea[key], 10) for key in ("who", "position", "attract", "offer")),
        "idea.sentence (35 words)": within(idea["sentence"], 35),
        "alternatives (sentence 35 words, why 15)":
            all(within(item["sentence"], 35) and within(item["why"], 15) for item in strategy["alternatives"]),
        "why (40 words)": within(strategy["why"], 40),
        "positioning (15 words)": within(strategy["positioning"], 15),
        "barrier.text (12 words)": within(strategy["barrier"]["text"], 12),
        "mix why (14 words)": all(within(item["why"], 14) for item in strategy["mix"]),
        "pillars (name two to four words, why 12)":
            all(2 <= words(item["name"]) <= 4 and within(item["why"], 12) for item in strategy["pillars"]),
        "focus (segment 8 words, problem and trigger 12)":
            within(focus["segment"], 8) and within(focus["problem"], 12) and within(focus["trigger"], 12),
        "focus.objections and focus.where (8 words each)":
            all(within(item, 8) for item in focus["objections"] + focus["where"]),
        "offer (what 8 words, why 15, action 6)":
            within(offer["what"], 8) and within(offer["why"], 15) and within(offer["action"], 6),
        "ladder (what 8 words, why 12)":
            all(within(ladder[step]["what"], 8) and within(ladder[step]["why"], 12) for step in ("entry", "core")),
        "ads.without (12 words)": within(strategy["ads"]["without"], 12),
    }
    return [field for field, kept in limits.items() if not kept]


def check_limits(strategy: Strategy, brief: dict[str, Any]) -> bool:
    return not over_limit(strategy)


def check_shares(strategy: Strategy, brief: dict[str, Any]) -> bool:
    def whole(items: list[dict[str, Any]], key: str) -> bool:
        shares = [item["share"] for item in items]
        names = [item[key].lower() for item in items]
        return all(type(share) is int and share >= 5 for share in shares) and sum(shares) == 100 \
            and len(set(names)) == len(names)
    return whole(strategy["mix"], "approach") and whole(strategy["pillars"], "name")


def check_funnel(strategy: Strategy, brief: dict[str, Any]) -> bool:
    funnel = strategy["funnel"]
    return [stage["stage"] for stage in funnel] == STAGES and all(
        within(stage["goal"], 10) and within(stage["metric"], 5) and within(stage["cusoDoes"], 20)
        and stage["cusoDoes"].startswith(("I ", "Nothing here"))
        and (stage["youDo"] == "" or (within(stage["youDo"], 20) and stage["youDo"].startswith("You ")))
        for stage in funnel)


def check_barrier_mix(strategy: Strategy, brief: dict[str, Any]) -> bool:
    shares = {item["approach"]: item["share"] for item in strategy["mix"]}
    return bool(MIX_FOR_BARRIER[strategy["barrier"]["kind"]] & shares.keys()) \
        and shares.get("promotional", 0) <= MAX_PROMOTIONAL


def check_core_offer(strategy: Strategy, brief: dict[str, Any]) -> bool:
    return not NOT_A_CORE_OFFER.search(strategy["ladder"]["core"]["what"])


def check_competitor(strategy: Strategy, brief: dict[str, Any]) -> bool:
    competitors = brief["profile"]["competitors"]
    return not competitors or any(name.lower() in strategy["why"].lower() for name in competitors)


def check_grounded(strategy: Strategy, brief: dict[str, Any]) -> bool:
    """What the strategy says the business offers or has proven holds no number the Brand Brain lacks."""
    claims = [strategy["offer"], strategy["ladder"], strategy["idea"]["offer"], strategy["idea"]["position"],
              strategy["why"], strategy["positioning"], [item["why"] for item in strategy["pillars"] + strategy["mix"]]]
    return all(numbers(text) <= numbers(render_brief(brief)) for text in texts(claims))


def check_plain_words(strategy: Strategy, brief: dict[str, Any]) -> bool:
    return not any(JARGON.search(text) for text in owner_reads(strategy) + list(texts(strategy["questions"])))


def check_questions(strategy: Strategy, brief: dict[str, Any]) -> bool:
    return all(
        within(item["question"], 15) and item["question"].endswith("?") and YES_NO_OPENING.match(item["question"])
        and not ASKS_FOR_NOTHING.search(item["question"]) and not ABOUT_ADS.search(item["question"])
        and within(item["statement"], 40)
        for item in strategy["questions"])


def check_ads(strategy: Strategy, brief: dict[str, Any]) -> bool:
    ads, suggest = strategy["ads"], strategy["ads"].get("suggest")
    if ads["monthly"] != 0 or any(ABOUT_ADS.search(text) for text in owner_reads(strategy) if text != ads["without"]):
        return False
    if brief["scenario"]["no_ads"]:
        return suggest is None
    return isinstance(suggest, dict) and suggest["channel"] in AD_CHANNELS and suggest["monthly"] > 0


def check_alternatives(strategy: Strategy, brief: dict[str, Any]) -> bool:
    sentences = [strategy["idea"]["sentence"]] + [item["sentence"] for item in strategy["alternatives"]]
    bags = [set(WORD.findall(sentence.lower())) for sentence in sentences]
    return all(len(a & b) / len(a | b) < 0.6 for index, a in enumerate(bags) for b in bags[index + 1:])


CHECKS: dict[str, Callable[[Strategy, dict[str, Any]], bool]] = {
    "shape": check_shape, "limits": check_limits, "shares": check_shares, "funnel": check_funnel,
    "barrier_mix": check_barrier_mix, "core_offer": check_core_offer, "competitor": check_competitor,
    "grounded": check_grounded, "plain_words": check_plain_words, "questions": check_questions, "ads": check_ads,
    "alternatives": check_alternatives,
}


def run(check: Callable[[Strategy, dict[str, Any]], bool], strategy: Strategy, brief: dict[str, Any]) -> bool:
    try:
        return bool(check(strategy, brief))
    except (KeyError, TypeError, AttributeError, ZeroDivisionError):
        return False


def check_memo(memo: str, brief: dict[str, Any]) -> dict[str, bool]:
    strategy = parse_strategy(memo)
    results = {"json": strategy is not None}
    results.update({name: strategy is not None and run(check, strategy, brief) for name, check in CHECKS.items()})
    return results


def score_memo(memo: str, brief: dict[str, Any]) -> float:
    results = check_memo(memo, brief)
    return sum(results.values()) / len(results)
