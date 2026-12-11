from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.providers import ProviderError, get_provider
from app.routing import route_chat
from app.schemas import ChatMessage


def test_chat_completions_stub(client: TestClient, api_key: str) -> None:
    resp = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "stub-chat",
            "messages": [{"role": "user", "content": "hello gateway"}],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "chat.completion"
    assert data["model"] == "stub-chat"
    assert data["provider"] == "stub"
    assert "hello gateway" in data["choices"][0]["message"]["content"]
    assert data["usage"]["total_tokens"] > 0


def test_default_model(client: TestClient, api_key: str) -> None:
    resp = client.post(
        "/v1/chat/completions",
        headers={"X-Api-Key": api_key},
        json={"messages": [{"role": "user", "content": "default"}]},
    )
    assert resp.status_code == 200
    assert resp.json()["model"] == "stub-chat"


def test_fallback_provider_chain() -> None:
    routed = route_chat(
        model="stub-chat-with-fallback",
        messages=[ChatMessage(role="user", content="fallback please")],
    )
    assert routed.result.provider == "stub"
    assert routed.attempts[0].provider == "failing"
    assert routed.attempts[0].ok is False
    assert routed.attempts[1].provider == "stub"
    assert routed.attempts[1].ok is True


def test_failing_provider_raises() -> None:
    with pytest.raises(ProviderError):
        get_provider("failing").chat(
            model="x", messages=[ChatMessage(role="user", content="x")]
        )


def test_stream_rejected(client: TestClient, api_key: str) -> None:
    resp = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "messages": [{"role": "user", "content": "x"}],
            "stream": True,
        },
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "stream_not_supported"


def test_fallback_via_http(client: TestClient, api_key: str) -> None:
    resp = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "stub-chat-with-fallback",
            "messages": [{"role": "user", "content": "via http"}],
        },
    )
    assert resp.status_code == 200
    assert resp.json()["provider"] == "stub"
    assert "via http" in resp.json()["choices"][0]["message"]["content"]
