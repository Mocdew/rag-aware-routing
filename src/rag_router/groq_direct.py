"""Minimal Groq client for servers that cannot fit LiteLLM, such as the Vercel function."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
TIMEOUT_S = 18.0  # Three calls in a row still fit in the function's 60 seconds


class GroqAPIError(RuntimeError):
    """A failed Groq request. `status_code` matches the attribute LiteLLM errors carry."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def completion(
    *, model: str, api_key: str, transport: httpx.BaseTransport | None = None, **body: Any
) -> SimpleNamespace:
    """Call Groq and return the response fields the gateway reads from LiteLLM's response."""
    with httpx.Client(timeout=TIMEOUT_S, transport=transport) as client:
        res = client.post(
            GROQ_CHAT_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": model.removeprefix("groq/"), **body},
        )
    if res.is_error:
        raise GroqAPIError(res.status_code, res.text[:500])
    data = res.json()
    choice = data["choices"][0]
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=choice["message"].get("content")),
                finish_reason=choice.get("finish_reason"),
            )
        ],
        usage=SimpleNamespace(**(data.get("usage") or {})),
    )
