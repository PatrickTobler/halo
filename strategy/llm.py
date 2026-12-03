"""OpenAI-compatible chat client over urllib, with retries and a thread pool."""

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

BASE_URL = os.environ.get("STRATEGY_LLM_BASE_URL", "https://openrouter.ai/api/v1")
API_KEY_VAR = os.environ.get("STRATEGY_LLM_KEY_VAR", "OPENROUTER_API_KEY")
REASONING_HEADROOM = 3000


def chat(model: str, messages: list[dict[str, str]], *, temperature: float = 0.7, max_tokens: int = 1200,
         seed: int | None = None, json_mode: bool = False, base_url: str = BASE_URL,
         api_key: str | None = None) -> str:
    # On OpenRouter the token cap covers hidden reasoning too, so it stays well above the visible answer.
    body: dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature,
                            "max_tokens": max_tokens}
    if "openrouter.ai" in base_url:
        body |= {"max_tokens": max_tokens + REASONING_HEADROOM, "reasoning": {"effort": "low"}}
    if seed is not None:
        body["seed"] = seed
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    request = urllib.request.Request(
        f"{base_url}/chat/completions", json.dumps(body).encode(),
        {"content-type": "application/json", "authorization": f"Bearer {api_key or os.environ[API_KEY_VAR]}"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                reply = json.load(response)
            content = reply["choices"][0]["message"]["content"]
            if content:
                return content
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError):
            pass
        time.sleep(2 ** attempt)
    raise RuntimeError(f"{model}: no reply after 5 attempts")


def parse_json(text: str) -> dict[str, Any]:
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1])


def map_concurrent[T, R](function: Callable[[T], R], items: Iterable[T], workers: int = 8) -> list[R | None]:
    """Apply `function` to every item; an item that raises yields None."""
    def guarded(item: T) -> R | None:
        try:
            return function(item)
        except Exception as error:  # noqa: BLE001 - one bad item must not stop a batch
            print(f"skip: {error}", flush=True)
            return None
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(guarded, items))
