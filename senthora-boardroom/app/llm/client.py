"""LLM client with two provider backends: OpenAI-compatible and Anthropic.

The Reset/Odysseus ecosystem talks to OpenAI-shaped endpoints (OpenAI, LM Studio,
Ollama `/v1`, vLLM), but the boardroom's intended backend is Claude (Opus 4.8 /
Fable 5), whose native Messages API has a different wire format. This client
supports both and picks one via `BOARDROOM_LLM_PROVIDER` (or auto-detects).

Configuration (env, read once at construction):
  BOARDROOM_LLM_PROVIDER   "openai" | "anthropic" (auto-detected if unset)
  BOARDROOM_LLM_BASE_URL   openai:   e.g. http://host.docker.internal:1234/v1
                           anthropic: defaults to https://api.anthropic.com
  BOARDROOM_LLM_API_KEY    bearer/key; falls back to OPENAI_API_KEY (openai)
                           or ANTHROPIC_API_KEY (anthropic)
  BOARDROOM_LLM_MODEL      model id (per-provider default if unset)
  BOARDROOM_LLM_TEMPERATURE / _MAX_TOKENS / _TIMEOUT
  BOARDROOM_ANTHROPIC_VERSION   anthropic-version header (default 2023-06-01)

Auto-detection (when BOARDROOM_LLM_PROVIDER is unset): "anthropic" if the base
URL contains "anthropic" or the model id starts with "claude"/"fable", else
"openai".

When the resolved provider isn't configured (`is_configured == False`),
`complete()` raises LLMNotConfigured; the orchestrator catches that and returns
its deterministic offline synthesis instead of failing the request.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import httpx

logger = logging.getLogger("boardroom.llm")

PROVIDER_OPENAI = "openai"
PROVIDER_ANTHROPIC = "anthropic"
DEFAULT_ANTHROPIC_BASE = "https://api.anthropic.com"
DEFAULT_OPENAI_MODEL = "gpt-3.5-turbo"
DEFAULT_ANTHROPIC_MODEL = "claude-opus-4-8"


class LLMError(RuntimeError):
    """Raised when the upstream LLM call fails (network / HTTP / bad payload)."""


class LLMNotConfigured(LLMError):
    """Raised when the resolved provider has no usable configuration."""


class LLMConfig:
    """LLM connection settings, resolved from the environment."""

    def __init__(self) -> None:
        base_url_env = (os.getenv("BOARDROOM_LLM_BASE_URL") or "").rstrip("/")
        model_env = (os.getenv("BOARDROOM_LLM_MODEL") or "").strip()

        self.provider: str = _resolve_provider(base_url_env, model_env)

        if self.provider == PROVIDER_ANTHROPIC:
            self.base_url = base_url_env or DEFAULT_ANTHROPIC_BASE
            self.api_key = (
                os.getenv("BOARDROOM_LLM_API_KEY")
                or os.getenv("ANTHROPIC_API_KEY")
                or ""
            )
            self.model = model_env or DEFAULT_ANTHROPIC_MODEL
        else:
            self.base_url = base_url_env
            self.api_key = (
                os.getenv("BOARDROOM_LLM_API_KEY")
                or os.getenv("OPENAI_API_KEY")
                or ""
            )
            self.model = model_env or DEFAULT_OPENAI_MODEL

        self.anthropic_version = os.getenv("BOARDROOM_ANTHROPIC_VERSION", "2023-06-01")
        self.temperature = _env_float("BOARDROOM_LLM_TEMPERATURE", 0.4)
        self.max_tokens = _env_int("BOARDROOM_LLM_MAX_TOKENS", 1200)
        self.timeout = _env_float("BOARDROOM_LLM_TIMEOUT", 90.0)

    @property
    def is_configured(self) -> bool:
        # Anthropic always has a default base URL, so the real gate is the key.
        # OpenAI-compatible local servers may need no key, so the gate is the URL.
        if self.provider == PROVIDER_ANTHROPIC:
            return bool(self.api_key)
        return bool(self.base_url)

    def describe(self) -> dict:
        """Non-secret summary for the /health endpoint."""
        return {
            "provider": self.provider,
            "configured": self.is_configured,
            "base_url": self.base_url or None,
            "model": self.model,
            "has_api_key": bool(self.api_key),
        }


class LLMClient:
    """Async client that speaks either OpenAI Chat Completions or Anthropic Messages."""

    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        self.config = config or LLMConfig()

    @property
    def is_configured(self) -> bool:
        return self.config.is_configured

    async def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Run a single system+user completion and return the assistant text."""
        if not self.is_configured:
            raise LLMNotConfigured(
                f"{self.config.provider} provider is not configured "
                "(missing base URL or API key)."
            )

        temp = self.config.temperature if temperature is None else temperature
        tokens = self.config.max_tokens if max_tokens is None else max_tokens

        if self.config.provider == PROVIDER_ANTHROPIC:
            return await self._complete_anthropic(system, user, temp, tokens)
        return await self._complete_openai(system, user, temp, tokens)

    # ------------------------------------------------------------------ #
    async def _complete_openai(
        self, system: str, user: str, temperature: float, max_tokens: int
    ) -> str:
        url = f"{self.config.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = await self._post(url, headers, payload)
        try:
            return (data["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected OpenAI response shape: {exc}") from exc

    async def _complete_anthropic(
        self, system: str, user: str, temperature: float, max_tokens: int
    ) -> str:
        url = f"{self.config.base_url}/v1/messages"
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.config.api_key,
            "anthropic-version": self.config.anthropic_version,
        }
        payload = {
            "model": self.config.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        data = await self._post(url, headers, payload)
        try:
            blocks = data.get("content") or []
            text = "".join(
                b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"
            )
            return text.strip()
        except (AttributeError, TypeError) as exc:
            raise LLMError(f"Unexpected Anthropic response shape: {exc}") from exc

    async def _post(self, url: str, headers: dict, payload: dict) -> dict:
        try:
            async with httpx.AsyncClient(timeout=self.config.timeout) as client:
                response = await client.post(url, json=payload, headers=headers)
        except httpx.RequestError as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc

        if response.status_code >= 400:
            raise LLMError(
                f"LLM endpoint returned {response.status_code}: {response.text[:500]}"
            )
        try:
            return response.json()
        except ValueError as exc:
            raise LLMError(f"LLM returned non-JSON response: {exc}") from exc


def _resolve_provider(base_url: str, model: str) -> str:
    explicit = (os.getenv("BOARDROOM_LLM_PROVIDER") or "").strip().lower()
    if explicit in (PROVIDER_OPENAI, PROVIDER_ANTHROPIC):
        return explicit
    haystack = f"{base_url} {model}".lower()
    if "anthropic" in haystack or model.lower().startswith(("claude", "fable")):
        return PROVIDER_ANTHROPIC
    return PROVIDER_OPENAI


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        logger.warning("Invalid float for %s; using default %s", name, default)
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        logger.warning("Invalid int for %s; using default %s", name, default)
        return default
