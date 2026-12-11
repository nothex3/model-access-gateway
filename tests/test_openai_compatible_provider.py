from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from app.providers.base import ProviderError
from app.providers.openai_compatible import OpenAICompatibleProvider
from app.routing import route_chat
from app.schemas import ChatMessage


def _mock_transport(handler):
    return httpx.MockTransport(handler)


def test_openai_compatible_success(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_LLM_API_KEY", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        assert request.headers["Authorization"] == "Bearer test-key"
        body = json.loads(request.content.decode())
        assert body["model"] == "demo-model"
        assert body["messages"][0]["content"] == "hi"
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "model": "demo-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "hello from mock"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 4,
                    "total_tokens": 7,
                },
            },
        )

    provider = OpenAICompatibleProvider(
        name="mockllm",
        base_url="https://example.test/v1",
        api_key_env="TEST_LLM_API_KEY",
    )

    original_client = httpx.Client

    def client_factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = _mock_transport(handler)
        return original_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)

    result = provider.chat(
        model="demo-model",
        messages=[ChatMessage(role="user", content="hi")],
        temperature=0.2,
        max_tokens=64,
    )
    assert result.content == "hello from mock"
    assert result.provider == "mockllm"
    assert result.model == "demo-model"
    assert result.prompt_tokens == 3
    assert result.completion_tokens == 4


def test_openai_compatible_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_LLM_API_KEY", raising=False)
    provider = OpenAICompatibleProvider(
        name="mockllm",
        base_url="https://example.test/v1",
        api_key_env="TEST_LLM_API_KEY",
    )
    with pytest.raises(ProviderError, match="TEST_LLM_API_KEY"):
        provider.chat(
            model="demo-model",
            messages=[ChatMessage(role="user", content="hi")],
        )


def test_openai_compatible_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_LLM_API_KEY", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:  # noqa: ARG001
        return httpx.Response(429, text="rate limited")

    provider = OpenAICompatibleProvider(
        name="mockllm",
        base_url="https://example.test/v1",
        api_key_env="TEST_LLM_API_KEY",
    )
    original_client = httpx.Client

    def client_factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = _mock_transport(handler)
        return original_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)

    with pytest.raises(ProviderError, match="HTTP 429"):
        provider.chat(
            model="demo-model",
            messages=[ChatMessage(role="user", content="hi")],
        )


def test_groq_route_falls_back_to_stub_without_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    routed = route_chat(
        model="groq-llama",
        messages=[ChatMessage(role="user", content="fallback to stub")],
    )
    assert routed.result.provider == "stub"
    assert routed.attempts[0].provider == "groq"
    assert routed.attempts[0].ok is False
    assert routed.attempts[1].provider == "stub"
    assert routed.attempts[1].ok is True
    assert "fallback to stub" in routed.result.content


def test_openrouter_route_uses_live_provider_when_mocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        assert "openrouter.ai" in str(request.url) or request.url.host == "openrouter.ai"
        return httpx.Response(
            200,
            json={
                "model": "meta-llama/llama-3.2-3b-instruct:free",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "live openrouter reply",
                        }
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 6},
            },
        )

    original_client = httpx.Client

    def client_factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = _mock_transport(handler)
        return original_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)

    routed = route_chat(
        model="openrouter-free",
        messages=[ChatMessage(role="user", content="ping")],
    )
    assert routed.result.provider == "openrouter"
    assert routed.result.content == "live openrouter reply"
    assert routed.result.model == "openrouter-free"
    assert routed.attempts[0].ok is True
