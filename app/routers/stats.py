from __future__ import annotations

from fastapi import APIRouter, Depends, Header
from sqlalchemy.orm import Session

from app.db import get_db
from app.keys import resolve_api_key
from app.metering import build_stats
from app.schemas import StatsResponse

router = APIRouter(prefix="/v1", tags=["stats"])


@router.get("/stats", response_model=StatsResponse)
def get_stats(
    db: Session = Depends(get_db),
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
    x_client_id: str | None = Header(default=None),
) -> StatsResponse:
    api_key = resolve_api_key(db, authorization, x_api_key, x_client_id)
    return build_stats(db, api_key)
