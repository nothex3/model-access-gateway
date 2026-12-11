from __future__ import annotations

from fastapi.testclient import TestClient


def test_idempotent_replay(client: TestClient, api_key: str) -> None:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Idempotency-Key": "idem-1",
    }
    body = {
        "model": "stub-chat",
        "messages": [{"role": "user", "content": "same"}],
    }
    first = client.post("/v1/chat/completions", headers=headers, json=body)
    assert first.status_code == 200
    first_id = first.json()["id"]

    second = client.post("/v1/chat/completions", headers=headers, json=body)
    assert second.status_code == 200
    assert second.headers.get("Idempotent-Replayed") == "true"
    assert second.json()["id"] == first_id

    # Replay must not consume another quota unit beyond the first request.
    stats = client.get("/v1/stats", headers={"Authorization": f"Bearer {api_key}"})
    assert stats.status_code == 200
    assert stats.json()["request_count"] == 1


def test_idempotency_conflict(client: TestClient, api_key: str) -> None:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Idempotency-Key": "idem-conflict",
    }
    first = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"messages": [{"role": "user", "content": "one"}]},
    )
    assert first.status_code == 200

    conflict = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"messages": [{"role": "user", "content": "two"}]},
    )
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "idempotency_conflict"
