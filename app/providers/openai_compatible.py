from __future__ import annotations

import os
from typing import Any

import httpx

from app.providers.base import Provider, ProviderError, ProviderResult
from app.schemas import ChatMessage

DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class OpenAICompatibleProvider(Provider):
    """HTTP chat provider for OpenAI-compatible APIs (Groq, OpenRouter, …)."""

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        api_key_env: str,
        base_url_env: str | None = None,
        timeout: float = 60.0,
        default_headers: dict[str, str] | None = None,
    ) -> None:
        self.name = name
        self._default_base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.base_url_env = base_url_env
        self.timeout = timeout
        self.default_headers = default_headers or {}

    def _resolve_base_url(self) -> str:
        if self.base_url_env:
            override = os.environ.get(self.base_url_env, "").strip()
            if override:
                return override.rstrip("/")
        return self._default_base_url

    def _api_key(self) -> str:
        key = os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise ProviderError(
                f"Provider '{self.name}' missing API key "
                f"(set {self.api_key_env} or use a stub fallback model)"
            )
        return key

    def chat(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None = 1.0,
        max_tokens: int | None = None,
    ) -> ProviderResult:
        api_key = self._api_key()
        base_url = self._resolve_base_url()
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            **self.default_headers,
        }
        url = f"{base_url}/chat/completions"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Provider '{self.name}' request failed: {exc}"
            ) from exc

        if resp.status_code >= 400:
            detail = resp.text[:500]
            raise ProviderError(
                f"Provider '{self.name}' HTTP {resp.status_code}: {detail}"
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderError(
                f"Provider '{self.name}' returned non-JSON response"
            ) from exc

        return self._parse_response(data, fallback_model=model)

    def _parse_response(
        self, data: dict[str, Any], *, fallback_model: str
    ) -> ProviderResult:
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(
                f"Provider '{self.name}' response missing choices"
            )
        message = choices[0].get("message") or {}
        content = message.get("content")
        if content is None:
            raise ProviderError(
                f"Provider '{self.name}' response missing message content"
            )
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        if prompt_tokens == 0 and completion_tokens == 0:
            # Some free endpoints omit usage; keep metering non-zero.
            prompt_tokens = max(1, len(str(content)) // 16)
            completion_tokens = max(1, len(str(content)) // 4)
        return ProviderResult(
            content=str(content),
            model=str(data.get("model") or fallback_model),
            provider=self.name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )


def build_default_openai_compatible_providers() -> dict[str, Provider]:
    """Named provider instances wired from public env conventions."""
    return {
        "groq": OpenAICompatibleProvider(
            name="groq",
            base_url=DEFAULT_GROQ_BASE_URL,
            api_key_env="GROQ_API_KEY",
            base_url_env="GROQ_BASE_URL",
        ),
        "openrouter": OpenAICompatibleProvider(
            name="openrouter",
            base_url=DEFAULT_OPENROUTER_BASE_URL,
            api_key_env="OPENROUTER_API_KEY",
            base_url_env="OPENROUTER_BASE_URL",
            default_headers={
                # OpenRouter recommends these; harmless if unset.
                "HTTP-Referer": os.environ.get(
                    "OPENROUTER_HTTP_REFERER", "https://github.com/nothex3/model-access-gateway"
                ),
                "X-Title": os.environ.get(
                    "OPENROUTER_APP_TITLE", "model-access-gateway"
                ),
            },
        ),
    }
