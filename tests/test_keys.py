from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient


def test_create_list_revoke_key(client: TestClient, admin_headers: dict[str, str]) -> None:
    create = client.post(
        "/v1/admin/keys",
        headers=admin_headers,
        json={"client_id": "acme", "label": "prod", "rpm_limit": 10, "rpd_limit": 50},
    )
    assert create.status_code == 200
    body = create.json()
    assert body["api_key"].startswith("lgw_")
    assert body["client_id"] == "acme"
    key_id = body["id"]

    listed = client.get("/v1/admin/keys", headers=admin_headers)
    assert listed.status_code == 200
    assert any(k["id"] == key_id for k in listed.json())

    revoked = client.post(f"/v1/admin/keys/{key_id}/revoke", headers=admin_headers)
    assert revoked.status_code == 200
    assert revoked.json()["active"] is False
    assert revoked.json()["revoked_at"] is not None

    chat = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {body['api_key']}"},
        json={"model": "stub-chat", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert chat.status_code == 401
    detail = chat.json().get("detail") or chat.json().get("error", {}).get("message", "")
    assert "revoked" in str(detail).lower()


def test_expired_key_rejected(client: TestClient, admin_headers: dict[str, str]) -> None:
    expires = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
    create = client.post(
        "/v1/admin/keys",
        headers=admin_headers,
        json={"client_id": "acme", "expires_at": expires},
    )
    assert create.status_code == 400


def test_future_expiry_then_expire_logic(
    client: TestClient, admin_headers: dict[str, str]
) -> None:
    expires = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    create = client.post(
        "/v1/admin/keys",
        headers=admin_headers,
        json={"client_id": "acme", "expires_at": expires},
    )
    assert create.status_code == 200
    api_key = create.json()["api_key"]
    ok = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"messages": [{"role": "user", "content": "ping"}]},
    )
    assert ok.status_code == 200


def test_client_binding(client: TestClient, admin_headers: dict[str, str]) -> None:
    create = client.post(
        "/v1/admin/keys",
        headers=admin_headers,
        json={
            "client_id": "acme",
            "bound_client_id": "mobile-app",
            "rpm_limit": 20,
            "rpd_limit": 200,
        },
    )
    assert create.status_code == 200
    api_key = create.json()["api_key"]

    denied = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"messages": [{"role": "user", "content": "x"}]},
    )
    assert denied.status_code == 403

    wrong = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "X-Client-Id": "other"},
        json={"messages": [{"role": "user", "content": "x"}]},
    )
    assert wrong.status_code == 403

    ok = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "X-Client-Id": "mobile-app"},
        json={"messages": [{"role": "user", "content": "x"}]},
    )
    assert ok.status_code == 200


def test_admin_required(client: TestClient) -> None:
    resp = client.post("/v1/admin/keys", json={"client_id": "x"})
    assert resp.status_code == 401
