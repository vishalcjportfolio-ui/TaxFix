"""Provider-agnostic LLM helper.

One `complete()` call, two possible back-ends chosen by config:

  * provider="anthropic"  -> Claude via the anthropic SDK (hosted).
  * provider="openai"     -> any OpenAI-compatible endpoint (Ollama / vLLM /
                             LM Studio) serving an open model such as Hermes 3.

Switching between Claude and a self-hosted Hermes is therefore a .env change,
not a code change. Agents call `llm.complete(...)`; they never import a vendor
SDK directly. `is_enabled()` lets callers keep a transparent offline fallback.
"""
from __future__ import annotations

import json
import urllib.request

from app.config import settings


def is_enabled() -> bool:
    """True if a real LLM back-end is configured, else callers fall back."""
    if settings.llm_provider == "anthropic":
        return bool(settings.anthropic_api_key)
    if settings.llm_provider == "openai":
        return bool(settings.openai_base_url)
    return False


def complete(
    prompt: str,
    system: str | None = None,
    max_tokens: int = 300,
    temperature: float = 0.0,
    timeout: float = 60.0,
) -> str:
    """Return the model's text reply. Raises on transport/parse failure so the
    caller can decide whether to fall back."""
    if settings.llm_provider == "anthropic":
        return _anthropic(prompt, system, max_tokens, temperature)
    if settings.llm_provider == "openai":
        return _openai_compatible(prompt, system, max_tokens, temperature, timeout)
    raise RuntimeError(f"Unknown llm_provider: {settings.llm_provider!r}")


def _anthropic(prompt: str, system: str | None, max_tokens: int, temperature: float) -> str:
    from anthropic import Anthropic

    client = Anthropic(api_key=settings.anthropic_api_key)
    kwargs = {
        "model": settings.llm_model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        kwargs["system"] = system
    msg = client.messages.create(**kwargs)
    return msg.content[0].text.strip()


def _openai_compatible(
    prompt: str, system: str | None, max_tokens: int, temperature: float, timeout: float
) -> str:
    """POST to {base_url}/chat/completions — works with Ollama, vLLM, LM Studio."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    body = json.dumps(
        {
            "model": settings.llm_model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
    ).encode("utf-8")

    url = settings.openai_base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    # Ollama ignores the key; vLLM / hosted gateways may require it.
    req.add_header("Authorization", f"Bearer {settings.openai_api_key or 'not-needed'}")

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()
