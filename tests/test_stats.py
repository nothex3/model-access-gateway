from __future__ import annotations

from fastapi.testclient import TestClient


def test_usage_stats(client: TestClient, api_key: str) -> None:
    headers = {"Authorization": f"Bearer {api_key}"}
    for i in range(3):
        resp = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={"messages": [{"role": "user", "content": f"msg-{i}"}]},
        )
        assert resp.status_code == 200

    stats = client.get("/v1/stats", headers=headers)
    assert stats.status_code == 200
    data = stats.json()
    assert data["request_count"] == 3
    assert data["total_tokens"] > 0
    assert data["current_minute_count"] == 3
    assert data["current_day_count"] == 3
    assert data["rpm_limit"] == 5


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
