"""
LLM provider abstraction.

The engine only needs one thing from an LLM: given a system prompt and a user
prompt, return text. Keeping the interface this small means swapping Claude for
OpenAI (or anything else) is trivial, and the rest of the codebase never imports a
vendor SDK directly.

For fully offline demos and tests there's no LLM call at all — the engine uses the
``HeuristicSqlGenerator`` / ``HeuristicNoSqlGenerator`` instead (see generators.py).
``EchoLLM`` exists only so unit tests can feed canned model output through the
LLM-backed code path.
"""
from __future__ import annotations

import os
from typing import Protocol


class LLMClient(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


class EchoLLM:
    """Returns a preset response. Used in tests to exercise the LLM code path."""

    name = "echo"

    def __init__(self, response: str = ""):
        self.response = response

    def complete(self, system: str, user: str) -> str:
        return self.response


class AnthropicLLM:
    """Claude via the Anthropic Messages API."""

    name = "anthropic"

    def __init__(self, model: str = "claude-opus-4-8", api_key: str | None = None,
                 max_tokens: int = 1024):
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Run `pip install anthropic` to use AnthropicLLM.") from exc
        self._client = anthropic.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
        self.model = model
        self.max_tokens = max_tokens

    def complete(self, system: str, user: str) -> str:  # pragma: no cover - needs key
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in msg.content if block.type == "text")


class OpenAILLM:
    """Any OpenAI-compatible chat-completions endpoint."""

    name = "openai"

    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None,
                 base_url: str | None = None, max_tokens: int = 1024):
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Run `pip install openai` to use OpenAILLM.") from exc
        self._client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"), base_url=base_url)
        self.model = model
        self.max_tokens = max_tokens

    def complete(self, system: str, user: str) -> str:  # pragma: no cover - needs key
        resp = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return resp.choices[0].message.content or ""


def build_llm(provider: str, **kwargs) -> LLMClient:
    provider = provider.lower()
    if provider in ("anthropic", "claude"):
        return AnthropicLLM(**kwargs)
    if provider in ("openai", "oai"):
        return OpenAILLM(**kwargs)
    if provider in ("gemini", "google"):
        # Gemini exposes an OpenAI-compatible Chat Completions endpoint, so we
        # reuse OpenAILLM and just point it at Google's base URL + Gemini key.
        kwargs.setdefault("base_url", "https://generativelanguage.googleapis.com/v1beta/openai/")
        kwargs.setdefault("api_key", os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
        return OpenAILLM(**kwargs)
    if provider == "groq":
        # Groq is also OpenAI-compatible — reuse OpenAILLM with Groq's base URL.
        kwargs.setdefault("base_url", "https://api.groq.com/openai/v1")
        kwargs.setdefault("api_key", os.getenv("GROQ_API_KEY"))
        return OpenAILLM(**kwargs)
    if provider == "echo":
        return EchoLLM(**kwargs)
    raise ValueError(f"Unknown LLM provider: {provider!r}")
