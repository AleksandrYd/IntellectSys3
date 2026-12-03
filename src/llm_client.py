import json
import time
from pathlib import Path

from openai import OpenAI

from harness import ROOT


def make_client(base_url: str, api_key: str) -> OpenAI:
    # Один запрос RRF+CE завис на 6 часов без ответа сервера; дальше режем по таймауту.
    return OpenAI(base_url=base_url, api_key=api_key, timeout=400.0)


def response_schema() -> dict:
    return json.loads((ROOT / "schema" / "verdict.json").read_text(encoding="utf-8"))


def chat(
    client: OpenAI,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    use_schema: bool,
) -> dict:
    kwargs = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if use_schema:
        kwargs["response_format"] = response_schema()
    started = time.perf_counter()
    response = client.chat.completions.create(**kwargs)
    finished = time.perf_counter()
    choice = response.choices[0]
    usage = response.usage
    return {
        "text": choice.message.content or "",
        "finish_reason": choice.finish_reason,
        "generation_time_s": finished - started,
        "prompt_tokens_server": None if usage is None else usage.prompt_tokens,
        "output_tokens": None if usage is None else usage.completion_tokens,
    }
