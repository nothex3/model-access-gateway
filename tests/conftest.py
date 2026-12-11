from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

# Ensure test DB path / settings before app import side effects.
os.environ["ADMIN_TOKEN"] = "test-admin-token"
os.environ["DATABASE_URL"] = "sqlite://"
os.environ["MODELS_CONFIG_PATH"] = str(
    Path(__file__).resolve().parents[1] / "config" / "models.yaml"
)

from app import db as db_module  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.db import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture()
def db_engine():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture()
def db_session(db_engine) -> Generator[Session, None, None]:
    TestingSession = sessionmaker(bind=db_engine, autocommit=False, autoflush=False)
    session = TestingSession()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture()
def client(db_engine) -> Generator[TestClient, None, None]:
    TestingSession = sessionmaker(bind=db_engine, autocommit=False, autoflush=False)

    def _override_db() -> Generator[Session, None, None]:
        session = TestingSession()
        try:
            yield session
        finally:
            session.close()

    previous_engine = db_module.engine
    previous_session = db_module.SessionLocal
    db_module.engine = db_engine
    db_module.SessionLocal = TestingSession
    app.dependency_overrides[get_db] = _override_db
    get_settings.cache_clear()
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()
    db_module.engine = previous_engine
    db_module.SessionLocal = previous_session
    get_settings.cache_clear()


@pytest.fixture()
def admin_headers() -> dict[str, str]:
    return {"X-Admin-Token": os.environ["ADMIN_TOKEN"]}


@pytest.fixture()
def api_key(client: TestClient, admin_headers: dict[str, str]) -> str:
    resp = client.post(
        "/v1/admin/keys",
        headers=admin_headers,
        json={
            "client_id": "demo-client",
            "label": "test",
            "rpm_limit": 5,
            "rpd_limit": 100,
            "quota_mode": "hard",
        },
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["api_key"]
