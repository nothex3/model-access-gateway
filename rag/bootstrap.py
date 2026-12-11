from __future__ import annotations

import time

import httpx


def ensure_gateway_api_key(
    *,
    base_url: str,
    admin_token: str,
    existing_key: str = "",
    client_id: str = "rag-assistant",
    label: str = "rag",
    retries: int = 30,
    delay_seconds: float = 1.0,
) -> str:
    """Return an API key for the RAG service, creating one via admin API if needed."""
    if existing_key.strip():
        return existing_key.strip()

    url = base_url.rstrip("/") + "/v1/admin/keys"
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.post(
                    url,
                    headers={
                        "X-Admin-Token": admin_token,
                        "Content-Type": "application/json",
                    },
                    json={
                        "client_id": client_id,
                        "label": label,
                        "rpm_limit": 120,
                        "rpd_limit": 50_000,
                        "quota_mode": "hard",
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                key = data.get("api_key")
                if not key:
                    raise RuntimeError(
                        f"Gateway key create response missing api_key: {data}"
                    )
                return str(key)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt == retries:
                break
            time.sleep(delay_seconds)
    raise RuntimeError(
        f"Could not create gateway API key after {retries} attempts: {last_error}"
    )
