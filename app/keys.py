from __future__ import annotations

from datetime import datetime, timezone

from fastapi import Header, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import ApiKey, UsageTotal
from app.schemas import CreateKeyRequest, CreateKeyResponse, KeyInfo
from app.security import generate_api_key, hash_api_key, key_prefix


def _aware(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def create_api_key(db: Session, payload: CreateKeyRequest) -> CreateKeyResponse:
    settings = get_settings()
    raw = generate_api_key()
    now = datetime.now(timezone.utc)
    expires = _aware(payload.expires_at)
    if expires is not None and expires <= now:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="expires_at must be in the future",
        )

    record = ApiKey(
        key_hash=hash_api_key(raw),
        key_prefix=key_prefix(raw),
        client_id=payload.client_id,
        label=payload.label,
        expires_at=expires,
        rpm_limit=payload.rpm_limit or settings.default_rpm,
        rpd_limit=payload.rpd_limit or settings.default_rpd,
        quota_mode=payload.quota_mode or settings.default_quota_mode,
        bound_client_id=payload.bound_client_id,
        created_at=now,
    )
    db.add(record)
    db.flush()
    db.add(UsageTotal(api_key_id=record.id))
    db.commit()
    db.refresh(record)

    return CreateKeyResponse(
        id=record.id,
        api_key=raw,
        key_prefix=record.key_prefix,
        client_id=record.client_id,
        label=record.label,
        expires_at=record.expires_at,
        rpm_limit=record.rpm_limit,
        rpd_limit=record.rpd_limit,
        quota_mode=record.quota_mode,
        bound_client_id=record.bound_client_id,
        created_at=record.created_at,
    )


def revoke_api_key(db: Session, key_id: int) -> KeyInfo:
    record = db.get(ApiKey, key_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Key not found")
    if record.revoked_at is None:
        record.revoked_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(record)
    return _to_info(record)


def list_keys(db: Session) -> list[KeyInfo]:
    rows = db.execute(select(ApiKey).order_by(ApiKey.id)).scalars().all()
    return [_to_info(r) for r in rows]


def get_key_info(db: Session, key_id: int) -> KeyInfo:
    record = db.get(ApiKey, key_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Key not found")
    return _to_info(record)


def _is_active(record: ApiKey, now: datetime | None = None) -> bool:
    now = now or datetime.now(timezone.utc)
    if record.revoked_at is not None:
        return False
    expires = _aware(record.expires_at)
    if expires is not None and expires <= now:
        return False
    return True


def _to_info(record: ApiKey) -> KeyInfo:
    return KeyInfo(
        id=record.id,
        key_prefix=record.key_prefix,
        client_id=record.client_id,
        label=record.label,
        expires_at=record.expires_at,
        revoked_at=record.revoked_at,
        rpm_limit=record.rpm_limit,
        rpd_limit=record.rpd_limit,
        quota_mode=record.quota_mode,
        bound_client_id=record.bound_client_id,
        created_at=record.created_at,
        active=_is_active(record),
    )


def resolve_api_key(
    db: Session,
    authorization: str | None,
    x_api_key: str | None = None,
    x_client_id: str | None = None,
) -> ApiKey:
    raw: str | None = None
    if x_api_key:
        raw = x_api_key.strip()
    elif authorization:
        parts = authorization.split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            raw = parts[1].strip()
        else:
            raw = authorization.strip()

    if not raw:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key",
        )

    digest = hash_api_key(raw)
    record = db.execute(select(ApiKey).where(ApiKey.key_hash == digest)).scalar_one_or_none()
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
        )

    now = datetime.now(timezone.utc)
    if record.revoked_at is not None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key revoked",
        )
    expires = _aware(record.expires_at)
    if expires is not None and expires <= now:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key expired",
        )

    if record.bound_client_id:
        if not x_client_id or x_client_id != record.bound_client_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Client binding mismatch",
            )

    return record


def require_admin(x_admin_token: str | None = Header(default=None)) -> None:
    settings = get_settings()
    if not x_admin_token or x_admin_token != settings.admin_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid admin token",
        )
