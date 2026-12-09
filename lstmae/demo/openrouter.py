"""Shared OpenRouter POST helper used by the alert explainer and the chat endpoint.

Keeps the single place that builds the request, sends it via httpx and extracts the reply, so
`explain.py` (one-shot alert explanation) and `chat.py` (multi-turn chat) stay DRY. The API key is
read from `config` (repo-root `.env`); it is never logged. Callers decide their own offline fallback.
"""

from __future__ import annotations

import httpx

from . import config


def configured() -> bool:
    """True when an OpenRouter API key is available (otherwise callers use their template fallback)."""
    return bool(config.OPENROUTER_API_KEY)


async def complete(messages: list[dict], *, max_tokens: int = 260, temperature: float = 0.2) -> str:
    """POST a chat-completion request to OpenRouter and return the assistant text.

    Raises on network/auth/quota/bad-model errors so the caller can fall back to a template.
    """
    body = {
        "model": config.OPENROUTER_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    headers = {
        "Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(config.OPENROUTER_URL, json=body, headers=headers)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
