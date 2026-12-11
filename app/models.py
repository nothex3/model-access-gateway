from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ApiKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    key_prefix: Mapped[str] = mapped_column(String(16), index=True)
    client_id: Mapped[str] = mapped_column(String(128), index=True)
    label: Mapped[str | None] = mapped_column(String(256), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    rpm_limit: Mapped[int] = mapped_column(Integer, default=60)
    rpd_limit: Mapped[int] = mapped_column(Integer, default=10_000)
    quota_mode: Mapped[str] = mapped_column(String(16), default="hard")  # hard | warn
    bound_client_id: Mapped[str | None] = mapped_column(String(128), nullable=True)

    usage_buckets: Mapped[list[UsageBucket]] = relationship(back_populates="api_key")
    usage_totals: Mapped[UsageTotal | None] = relationship(back_populates="api_key", uselist=False)
    idempotency_records: Mapped[list[IdempotencyRecord]] = relationship(
        back_populates="api_key"
    )


class UsageBucket(Base):
    """Per-window request counters used for RPM/RPD enforcement."""

    __tablename__ = "usage_buckets"
    __table_args__ = (
        UniqueConstraint("api_key_id", "window_type", "window_start", name="uq_bucket"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    api_key_id: Mapped[int] = mapped_column(ForeignKey("api_keys.id"), index=True)
    window_type: Mapped[str] = mapped_column(String(8))  # minute | day
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    request_count: Mapped[int] = mapped_column(Integer, default=0)

    api_key: Mapped[ApiKey] = relationship(back_populates="usage_buckets")


class UsageTotal(Base):
    """Lifetime metering counters per key."""

    __tablename__ = "usage_totals"

    api_key_id: Mapped[int] = mapped_column(ForeignKey("api_keys.id"), primary_key=True)
    request_count: Mapped[int] = mapped_column(Integer, default=0)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    last_request_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    api_key: Mapped[ApiKey] = relationship(back_populates="usage_totals")


class IdempotencyRecord(Base):
    __tablename__ = "idempotency_records"
    __table_args__ = (
        UniqueConstraint("api_key_id", "idempotency_key", name="uq_idem"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    api_key_id: Mapped[int] = mapped_column(ForeignKey("api_keys.id"), index=True)
    idempotency_key: Mapped[str] = mapped_column(String(128))
    request_fingerprint: Mapped[str] = mapped_column(String(64))
    status_code: Mapped[int] = mapped_column(Integer)
    response_body: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    completed: Mapped[bool] = mapped_column(Boolean, default=False)

    api_key: Mapped[ApiKey] = relationship(back_populates="idempotency_records")
