from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.models import ApiKey, UsageTotal
from app.quotas import current_counts
from app.schemas import StatsResponse


def record_usage(
    db: Session,
    api_key: ApiKey,
    *,
    prompt_tokens: int,
    completion_tokens: int,
) -> UsageTotal:
    totals = db.get(UsageTotal, api_key.id)
    if totals is None:
        totals = UsageTotal(api_key_id=api_key.id)
        db.add(totals)
        db.flush()

    totals.request_count += 1
    totals.prompt_tokens += prompt_tokens
    totals.completion_tokens += completion_tokens
    totals.total_tokens += prompt_tokens + completion_tokens
    totals.last_request_at = datetime.now(timezone.utc)
    db.flush()
    return totals


def build_stats(db: Session, api_key: ApiKey) -> StatsResponse:
    totals = db.get(UsageTotal, api_key.id)
    minute_count, day_count = current_counts(db, api_key.id)
    return StatsResponse(
        key_id=api_key.id,
        key_prefix=api_key.key_prefix,
        client_id=api_key.client_id,
        request_count=totals.request_count if totals else 0,
        prompt_tokens=totals.prompt_tokens if totals else 0,
        completion_tokens=totals.completion_tokens if totals else 0,
        total_tokens=totals.total_tokens if totals else 0,
        last_request_at=totals.last_request_at if totals else None,
        rpm_limit=api_key.rpm_limit,
        rpd_limit=api_key.rpd_limit,
        quota_mode=api_key.quota_mode,
        current_minute_count=minute_count,
        current_day_count=day_count,
    )
