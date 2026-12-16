"""Streaming client for the local vLLM server, shared by the benchmark scripts."""

import json
import os
import time
import urllib.request

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/")


def _post(payload: dict, timeout: float):
    request = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        json.dumps({"model": "qwen4", "chat_template_kwargs": {"enable_thinking": False}, **payload}).encode(),
        {"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(request, timeout=timeout)


def complete(payload: dict, timeout: float = 1800) -> dict:
    """Send one request and return the full response."""
    with _post(payload, timeout) as response:
        return json.load(response)


def stream(payload: dict, timeout: float = 600) -> dict:
    """Send one streaming request and return its text, token counts and timing."""
    payload = {**payload, "stream": True, "stream_options": {"include_usage": True}}
    start = time.time()
    first = None
    text = ""
    usage: dict = {}
    with _post(payload, timeout) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {}).get("content")
                if delta:
                    first = first or time.time()
                    text += delta
    end = time.time()
    if first is None:
        raise RuntimeError("the server returned no content")
    return {
        "text": text,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "first_token_at": first,
        "finished_at": end,
        "ttft_s": first - start,
        "decode_tok_s": (usage["completion_tokens"] - 1) / (end - first),
    }
