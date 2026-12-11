from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.providers.openai_compatible import OpenAICompatibleProvider
from app.providers.stub import StubProvider
from app.schemas import ChatMessage


def _parse_sse(body: str) -> list[dict[str, Any] | str]:
    events: list[dict[str, Any] | str] = []
    for block in body.split("\n\n"):
        line = block.strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:") :].strip()
        if data == "[DONE]":
            events.append("[DONE]")
        else:
            events.append(json.loads(data))
    return events


def test_stream_stub_sse(client: TestClient, api_key: str) -> None:
    resp = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "stub-chat",
            "messages": [{"role": "user", "content": "hello stream"}],
            "stream": True,
        },
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]

    events = _parse_sse(resp.text)
    assert events[-1] == "[DONE]"
    chunks = [e for e in events if isinstance(e, dict)]
    assert len(chunks) >= 3  # several deltas + stop
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)

    assembled = "".join(
        (c["choices"][0].get("delta") or {}).get("content") or "" for c in chunks
    )
    assert "hello stream" in assembled
    assert chunks[0]["choices"][0]["delta"].get("role") == "assistant"

    finish = next(c for c in chunks if c["choices"][0].get("finish_reason") == "stop")
    assert finish["usage"]["total_tokens"] > 0
    assert finish.get("provider") == "stub"

    stats = client.get("/v1/stats", headers={"Authorization": f"Bearer {api_key}"})
    assert stats.status_code == 200
    assert stats.json()["request_count"] == 1


def test_stream_quota_consumed_before_body(client: TestClient, api_key: str) -> None:
    # rpm_limit for fixture key is 5; exhaust with stream requests.
    for i in range(5):
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "messages": [{"role": "user", "content": f"s{i}"}],
                "stream": True,
            },
        )
        assert resp.status_code == 200
        assert "[DONE]" in resp.text

    blocked = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "messages": [{"role": "user", "content": "blocked"}],
            "stream": True,
        },
    )
    assert blocked.status_code == 429
    assert blocked.json()["error"]["code"] == "quota_exceeded"


def test_stream_idempotent_replay(client: TestClient, api_key: str) -> None:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Idempotency-Key": "stream-idem-1",
    }
    body = {
        "model": "stub-chat",
        "messages": [{"role": "user", "content": "same stream"}],
        "stream": True,
    }
    first = client.post("/v1/chat/completions", headers=headers, json=body)
    assert first.status_code == 200
    first_events = _parse_sse(first.text)
    first_id = next(e["id"] for e in first_events if isinstance(e, dict))

    second = client.post("/v1/chat/completions", headers=headers, json=body)
    assert second.status_code == 200
    assert second.headers.get("Idempotent-Replayed") == "true"
    assert "text/event-stream" in second.headers["content-type"]
    second_events = _parse_sse(second.text)
    assert second_events[-1] == "[DONE]"
    second_id = next(e["id"] for e in second_events if isinstance(e, dict))
    assert second_id == first_id

    stats = client.get("/v1/stats", headers={"Authorization": f"Bearer {api_key}"})
    assert stats.json()["request_count"] == 1


def test_non_stream_still_works(client: TestClient, api_key: str) -> None:
    resp = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "stub-chat",
            "messages": [{"role": "user", "content": "no stream"}],
        },
    )
    assert resp.status_code == 200
    assert resp.json()["object"] == "chat.completion"
    assert "no stream" in resp.json()["choices"][0]["message"]["content"]


def test_stub_provider_chat_stream_chunks() -> None:
    provider = StubProvider()
    chunks = list(
        provider.chat_stream(
            model="stub-chat",
            messages=[ChatMessage(role="user", content="piecewise")],
        )
    )
    content_chunks = [c for c in chunks if c.delta_content]
    assert len(content_chunks) >= 2
    assert chunks[0].delta_role == "assistant"
    assert chunks[-1].finish_reason == "stop"
    assert "".join(c.delta_content or "" for c in chunks).endswith("piecewise")


def test_openai_compatible_stream_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_LLM_API_KEY", "test-key")

    sse_body = (
        'data: {"id":"chatcmpl-x","object":"chat.completion.chunk","model":"demo",'
        '"choices":[{"index":0,"delta":{"role":"assistant","content":"Hel"},'
        '"finish_reason":null}]}\n\n'
        'data: {"id":"chatcmpl-x","object":"chat.completion.chunk","model":"demo",'
        '"choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":null}]}\n\n'
        'data: {"id":"chatcmpl-x","object":"chat.completion.chunk","model":"demo",'
        '"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],'
        '"usage":{"prompt_tokens":2,"completion_tokens":3,"total_tokens":5}}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        assert body["stream"] is True
        return httpx.Response(
            200,
            content=sse_body.encode(),
            headers={"Content-Type": "text/event-stream"},
        )

    provider = OpenAICompatibleProvider(
        name="mockllm",
        base_url="https://example.test/v1",
        api_key_env="TEST_LLM_API_KEY",
    )
    original_client = httpx.Client

    def client_factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(handler)
        return original_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)

    chunks = list(
        provider.chat_stream(
            model="demo",
            messages=[ChatMessage(role="user", content="hi")],
        )
    )
    assert "".join(c.delta_content or "" for c in chunks) == "Hello"
    assert any(c.finish_reason == "stop" for c in chunks)
    finish = next(c for c in chunks if c.finish_reason == "stop")
    assert finish.prompt_tokens == 2
    assert finish.completion_tokens == 3


def test_openai_compatible_stream_maps_http_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_LLM_API_KEY", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:  # noqa: ARG001
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "bad upstream request",
                    "type": "invalid_request_error",
                    "code": "bad_request",
                }
            },
        )

    provider = OpenAICompatibleProvider(
        name="mockllm",
        base_url="https://example.test/v1",
        api_key_env="TEST_LLM_API_KEY",
    )
    original_client = httpx.Client

    def client_factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(handler)
        return original_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)

    with pytest.raises(Exception, match="bad upstream request") as exc_info:
        list(
            provider.chat_stream(
                model="demo",
                messages=[ChatMessage(role="user", content="hi")],
            )
        )
    assert "HTTP 400" in str(exc_info.value)
