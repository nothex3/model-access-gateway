from __future__ import annotations

import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.db import Base, get_db
from app.keys import create_api_key
from app.main import app
from app.models import UsageBucket
from app.quotas import check_and_consume_quota
from app.schemas import CreateKeyRequest


def test_hard_rpm_reject(client: TestClient, admin_headers: dict[str, str]) -> None:
    create = client.post(
        "/v1/admin/keys",
        headers=admin_headers,
        json={
            "client_id": "rpm",
            "rpm_limit": 2,
            "rpd_limit": 100,
            "quota_mode": "hard",
        },
    )
    key = create.json()["api_key"]
    headers = {"Authorization": f"Bearer {key}"}
    body = {"messages": [{"role": "user", "content": "hi"}]}

    assert client.post("/v1/chat/completions", headers=headers, json=body).status_code == 200
    assert client.post("/v1/chat/completions", headers=headers, json=body).status_code == 200
    blocked = client.post("/v1/chat/completions", headers=headers, json=body)
    assert blocked.status_code == 429
    assert blocked.json()["error"]["code"] == "quota_exceeded"


def test_warn_mode_allows_over_limit(
    client: TestClient, admin_headers: dict[str, str]
) -> None:
    create = client.post(
        "/v1/admin/keys",
        headers=admin_headers,
        json={
            "client_id": "warn",
            "rpm_limit": 1,
            "rpd_limit": 100,
            "quota_mode": "warn",
        },
    )
    key = create.json()["api_key"]
    headers = {"Authorization": f"Bearer {key}"}
    body = {"messages": [{"role": "user", "content": "hi"}]}

    first = client.post("/v1/chat/completions", headers=headers, json=body)
    assert first.status_code == 200
    assert first.json()["quota_warnings"] == []

    second = client.post("/v1/chat/completions", headers=headers, json=body)
    assert second.status_code == 200
    assert second.json()["quota_warnings"]
    assert "RPM" in second.json()["quota_warnings"][0]
    assert "X-Quota-Warning" in second.headers


def test_race_safe_concurrent_quota_checks() -> None:
    """N concurrent consumers with RPM=M must yield exactly M successes."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "race.db"
        url = f"sqlite:///{db_path}"
        engine = create_engine(url, connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=engine)
        SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

        with SessionLocal() as db:
            created = create_api_key(
                db,
                CreateKeyRequest(
                    client_id="race",
                    rpm_limit=10,
                    rpd_limit=1000,
                    quota_mode="hard",
                ),
            )
            key_id = created.id

        rpm_limit = 10
        workers = 40
        barrier = threading.Barrier(workers)
        results: list[bool] = []
        lock = threading.Lock()

        def worker() -> bool:
            barrier.wait(timeout=10)
            db = SessionLocal()
            try:
                from app.models import ApiKey

                key = db.get(ApiKey, key_id)
                assert key is not None
                decision = check_and_consume_quota(db, key)
                return decision.allowed
            finally:
                db.close()

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(worker) for _ in range(workers)]
            for fut in as_completed(futures):
                with lock:
                    results.append(fut.result())

        allowed = sum(1 for r in results if r)
        denied = sum(1 for r in results if not r)
        assert allowed == rpm_limit, f"expected {rpm_limit} allowed, got {allowed}"
        assert denied == workers - rpm_limit

        with SessionLocal() as db:
            buckets = db.execute(
                select(UsageBucket).where(
                    UsageBucket.api_key_id == key_id,
                    UsageBucket.window_type == "minute",
                )
            ).scalars().all()
            assert len(buckets) == 1
            assert buckets[0].request_count == rpm_limit

        engine.dispose()


def test_race_safe_via_http() -> None:
    """Concurrent HTTP chat requests must not exceed the hard RPM."""
    from app.config import get_settings
    from app.db import make_engine
    from app import db as db_module

    previous_engine = db_module.engine
    previous_session = db_module.SessionLocal
    previous_url = os.environ.get("DATABASE_URL")

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "http-race.db"
        url = f"sqlite:///{db_path}"
        os.environ["DATABASE_URL"] = url
        os.environ["ADMIN_TOKEN"] = "test-admin-token"

        get_settings.cache_clear()
        engine = make_engine(url)
        db_module.engine = engine
        db_module.SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
        Base.metadata.create_all(bind=engine)

        def _override_db():
            session = db_module.SessionLocal()
            try:
                yield session
            finally:
                session.close()

        app.dependency_overrides[get_db] = _override_db

        try:
            with TestClient(app) as client:
                create = client.post(
                    "/v1/admin/keys",
                    headers={"X-Admin-Token": "test-admin-token"},
                    json={
                        "client_id": "http-race",
                        "rpm_limit": 5,
                        "rpd_limit": 1000,
                        "quota_mode": "hard",
                    },
                )
                assert create.status_code == 200
                key = create.json()["api_key"]
                headers = {"Authorization": f"Bearer {key}"}
                body = {"messages": [{"role": "user", "content": "race"}]}

                workers = 25
                barrier = threading.Barrier(workers)

                def hit() -> int:
                    barrier.wait(timeout=10)
                    # Each thread needs its own client/session for SQLite safety.
                    with TestClient(app) as local:
                        return local.post(
                            "/v1/chat/completions", headers=headers, json=body
                        ).status_code

                codes: list[int] = []
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [pool.submit(hit) for _ in range(workers)]
                    for fut in as_completed(futures):
                        codes.append(fut.result())

                assert codes.count(200) == 5
                assert codes.count(429) == 20
        finally:
            app.dependency_overrides.clear()
            engine.dispose()
            db_module.engine = previous_engine
            db_module.SessionLocal = previous_session
            if previous_url is None:
                os.environ.pop("DATABASE_URL", None)
            else:
                os.environ["DATABASE_URL"] = previous_url
            get_settings.cache_clear()
