from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import ApiKey, UsageBucket

# SQLite allows only one writer; serialize quota mutations across threads in-process.
_sqlite_quota_lock = threading.RLock()


@dataclass
class QuotaDecision:
    allowed: bool
    warnings: list[str]
    minute_count: int
    day_count: int
    reason: str | None = None


def _floor_minute(ts: datetime) -> datetime:
    ts = ts.astimezone(timezone.utc)
    return ts.replace(second=0, microsecond=0)


def _floor_day(ts: datetime) -> datetime:
    ts = ts.astimezone(timezone.utc)
    return ts.replace(hour=0, minute=0, second=0, microsecond=0)


def _get_or_create_bucket(
    db: Session,
    api_key_id: int,
    window_type: str,
    window_start: datetime,
) -> UsageBucket:
    bucket = db.execute(
        select(UsageBucket)
        .where(
            UsageBucket.api_key_id == api_key_id,
            UsageBucket.window_type == window_type,
            UsageBucket.window_start == window_start,
        )
        .with_for_update()
    ).scalar_one_or_none()
    if bucket is None:
        bucket = UsageBucket(
            api_key_id=api_key_id,
            window_type=window_type,
            window_start=window_start,
            request_count=0,
        )
        db.add(bucket)
        db.flush()
        bucket = db.execute(
            select(UsageBucket)
            .where(
                UsageBucket.api_key_id == api_key_id,
                UsageBucket.window_type == window_type,
                UsageBucket.window_start == window_start,
            )
            .with_for_update()
        ).scalar_one()
    return bucket


def check_and_consume_quota(
    db: Session,
    api_key: ApiKey,
    *,
    now: datetime | None = None,
) -> QuotaDecision:
    """Atomically check RPM/RPD and increment counters if allowed (or warn mode).

    Race-safe strategy:
    - SQLite: process-wide RLock + transactional read/modify/write (single-writer DB).
    - Postgres: SELECT … FOR UPDATE on the key and bucket rows.
    """
    now = now or datetime.now(timezone.utc)
    minute_start = _floor_minute(now)
    day_start = _floor_day(now)
    bind = db.get_bind()
    use_lock = bind.dialect.name == "sqlite"
    if use_lock:
        _sqlite_quota_lock.acquire()

    try:
        locked_key = db.execute(
            select(ApiKey).where(ApiKey.id == api_key.id).with_for_update()
        ).scalar_one()

        minute_bucket = _get_or_create_bucket(db, locked_key.id, "minute", minute_start)
        day_bucket = _get_or_create_bucket(db, locked_key.id, "day", day_start)

        next_minute = minute_bucket.request_count + 1
        next_day = day_bucket.request_count + 1
        warnings: list[str] = []
        hard = locked_key.quota_mode == "hard"

        if next_minute > locked_key.rpm_limit:
            msg = (
                f"RPM limit exceeded: {next_minute}/{locked_key.rpm_limit} "
                f"requests in the current minute"
            )
            if hard:
                db.rollback()
                return QuotaDecision(
                    allowed=False,
                    warnings=[],
                    minute_count=minute_bucket.request_count,
                    day_count=day_bucket.request_count,
                    reason=msg,
                )
            warnings.append(msg)

        if next_day > locked_key.rpd_limit:
            msg = (
                f"RPD limit exceeded: {next_day}/{locked_key.rpd_limit} "
                f"requests in the current day"
            )
            if hard:
                db.rollback()
                return QuotaDecision(
                    allowed=False,
                    warnings=[],
                    minute_count=minute_bucket.request_count,
                    day_count=day_bucket.request_count,
                    reason=msg,
                )
            warnings.append(msg)

        minute_bucket.request_count = next_minute
        day_bucket.request_count = next_day
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        if use_lock:
            _sqlite_quota_lock.release()

    return QuotaDecision(
        allowed=True,
        warnings=warnings,
        minute_count=next_minute,
        day_count=next_day,
    )


def current_counts(db: Session, api_key_id: int, now: datetime | None = None) -> tuple[int, int]:
    now = now or datetime.now(timezone.utc)
    minute_start = _floor_minute(now)
    day_start = _floor_day(now)
    minute = db.execute(
        select(UsageBucket).where(
            UsageBucket.api_key_id == api_key_id,
            UsageBucket.window_type == "minute",
            UsageBucket.window_start == minute_start,
        )
    ).scalar_one_or_none()
    day = db.execute(
        select(UsageBucket).where(
            UsageBucket.api_key_id == api_key_id,
            UsageBucket.window_type == "day",
            UsageBucket.window_start == day_start,
        )
    ).scalar_one_or_none()
    return (minute.request_count if minute else 0, day.request_count if day else 0)


def prune_old_buckets(db: Session, older_than: datetime | None = None) -> int:
    """Optional housekeeping: drop minute buckets older than 2 hours."""
    cutoff = older_than or (datetime.now(timezone.utc) - timedelta(hours=2))
    rows = (
        db.execute(
            select(UsageBucket).where(
                UsageBucket.window_type == "minute",
                UsageBucket.window_start < cutoff,
            )
        )
        .scalars()
        .all()
    )
    for row in rows:
        db.delete(row)
    db.commit()
    return len(rows)
