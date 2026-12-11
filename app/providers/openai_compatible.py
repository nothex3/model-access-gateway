from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx

from app.providers.base import (
    Provider,
    ProviderError,
    ProviderResult,
    ProviderStreamChunk,
)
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

    def _build_payload(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None,
        max_tokens: int | None,
        stream: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": stream,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if stream:
            # Ask OpenAI-compatible hosts for usage on the final chunk when supported.
            payload["stream_options"] = {"include_usage": True}
        return payload

    def _headers(self, api_key: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            **self.default_headers,
        }

    def _raise_http_error(self, resp: httpx.Response) -> None:
        detail = resp.text[:500]
        message = detail
        try:
            data = resp.json()
            err = data.get("error") if isinstance(data, dict) else None
            if isinstance(err, dict) and err.get("message"):
                message = str(err["message"])
            elif isinstance(err, str):
                message = err
        except ValueError:
            pass
        raise ProviderError(
            f"Provider '{self.name}' HTTP {resp.status_code}: {message}"
        )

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
        payload = self._build_payload(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
        )
        url = f"{base_url}/chat/completions"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, headers=self._headers(api_key), json=payload)
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Provider '{self.name}' request failed: {exc}"
            ) from exc

        if resp.status_code >= 400:
            self._raise_http_error(resp)

        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderError(
                f"Provider '{self.name}' returned non-JSON response"
            ) from exc

        return self._parse_response(data, fallback_model=model)

    def chat_stream(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None = 1.0,
        max_tokens: int | None = None,
    ) -> Iterator[ProviderStreamChunk]:
        api_key = self._api_key()
        base_url = self._resolve_base_url()
        payload = self._build_payload(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        url = f"{base_url}/chat/completions"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                with client.stream(
                    "POST", url, headers=self._headers(api_key), json=payload
                ) as resp:
                    if resp.status_code >= 400:
                        # Read body so we can map OpenAI-style errors.
                        resp.read()
                        self._raise_http_error(resp)

                    yielded = False
                    saw_finish = False
                    prompt_tokens: int | None = None
                    completion_tokens: int | None = None
                    upstream_model = model

                    for line in resp.iter_lines():
                        if not line:
                            continue
                        if line.startswith(":"):
                            # SSE comment / keepalive
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str:
                            continue
                        if data_str == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                        except json.JSONDecodeError as exc:
                            raise ProviderError(
                                f"Provider '{self.name}' returned invalid SSE JSON"
                            ) from exc

                        if isinstance(data, dict) and data.get("error"):
                            err = data["error"]
                            if isinstance(err, dict):
                                msg = str(err.get("message") or err)
                            else:
                                msg = str(err)
                            raise ProviderError(
                                f"Provider '{self.name}' stream error: {msg}"
                            )

                        if isinstance(data, dict) and data.get("model"):
                            upstream_model = str(data["model"])

                        usage = data.get("usage") if isinstance(data, dict) else None
                        if isinstance(usage, dict):
                            if usage.get("prompt_tokens") is not None:
                                prompt_tokens = int(usage["prompt_tokens"])
                            if usage.get("completion_tokens") is not None:
                                completion_tokens = int(usage["completion_tokens"])

                        choices = (
                            (data.get("choices") or []) if isinstance(data, dict) else []
                        )
                        if not choices:
                            # Usage-only final frame from some hosts.
                            if prompt_tokens is not None or completion_tokens is not None:
                                yielded = True
                                finish = None if saw_finish else "stop"
                                if finish:
                                    saw_finish = True
                                yield ProviderStreamChunk(
                                    model=upstream_model,
                                    provider=self.name,
                                    finish_reason=finish,
                                    prompt_tokens=prompt_tokens,
                                    completion_tokens=completion_tokens,
                                )
                            continue

                        choice = choices[0] or {}
                        delta = choice.get("delta") or {}
                        finish_reason = choice.get("finish_reason")
                        role = delta.get("role")
                        content = delta.get("content")

                        if role is None and content is None and not finish_reason:
                            continue

                        if finish_reason:
                            saw_finish = True
                        yielded = True
                        yield ProviderStreamChunk(
                            model=upstream_model,
                            provider=self.name,
                            delta_role=str(role) if role is not None else None,
                            delta_content=(
                                str(content) if content is not None else None
                            ),
                            finish_reason=(
                                str(finish_reason) if finish_reason else None
                            ),
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                        )

                    if not yielded:
                        raise ProviderError(
                            f"Provider '{self.name}' stream produced no chunks"
                        )
                    if not saw_finish:
                        yield ProviderStreamChunk(
                            model=upstream_model,
                            provider=self.name,
                            finish_reason="stop",
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                        )
        except ProviderError:
            raise
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Provider '{self.name}' stream request failed: {exc}"
            ) from exc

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
