from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db import get_db
from app.keys import create_api_key, get_key_info, list_keys, require_admin, revoke_api_key
from app.schemas import CreateKeyRequest, CreateKeyResponse, KeyInfo

router = APIRouter(prefix="/v1/admin/keys", tags=["keys"])


@router.post("", response_model=CreateKeyResponse, dependencies=[Depends(require_admin)])
def create_key(payload: CreateKeyRequest, db: Session = Depends(get_db)) -> CreateKeyResponse:
    return create_api_key(db, payload)


@router.get("", response_model=list[KeyInfo], dependencies=[Depends(require_admin)])
def list_all_keys(db: Session = Depends(get_db)) -> list[KeyInfo]:
    return list_keys(db)


@router.get("/{key_id}", response_model=KeyInfo, dependencies=[Depends(require_admin)])
def get_key(key_id: int, db: Session = Depends(get_db)) -> KeyInfo:
    return get_key_info(db, key_id)


@router.post("/{key_id}/revoke", response_model=KeyInfo, dependencies=[Depends(require_admin)])
def revoke_key(key_id: int, db: Session = Depends(get_db)) -> KeyInfo:
    return revoke_api_key(db, key_id)
