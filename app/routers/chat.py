from __future__ import annotations

import json
import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends, Header, Response
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_db
from app.keys import resolve_api_key
from app.metering import record_usage
from app.models import IdempotencyRecord
from app.providers import ProviderError
from app.quotas import check_and_consume_quota
from app.routing import route_chat
from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Usage,
)
from app.security import fingerprint_request

router = APIRouter(prefix="/v1", tags=["chat"])


def _openai_error(
    status_code: int, message: str, err_type: str, code: str | None = None
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": err_type,
                "param": None,
                "code": code,
            }
        },
    )


@router.post("/chat/completions")
def chat_completions(
    payload: ChatCompletionRequest,
    db: Session = Depends(get_db),
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
    x_client_id: str | None = Header(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> Response:
    if payload.stream:
        return _openai_error(
            400,
            "Streaming is not supported in this MVP",
            "invalid_request_error",
            "stream_not_supported",
        )

    api_key = resolve_api_key(db, authorization, x_api_key, x_client_id)
    # Canonical fingerprint from parsed body (order-stable via model_dump).
    raw_body = payload.model_dump_json()
    fp = fingerprint_request(raw_body)

    if idempotency_key:
        existing = db.execute(
            select(IdempotencyRecord).where(
                IdempotencyRecord.api_key_id == api_key.id,
                IdempotencyRecord.idempotency_key == idempotency_key,
            )
        ).scalar_one_or_none()
        if existing is not None:
            if existing.request_fingerprint != fp:
                return _openai_error(
                    409,
                    "Idempotency-Key reused with a different request body",
                    "invalid_request_error",
                    "idempotency_conflict",
                )
            if existing.completed:
                return Response(
                    content=existing.response_body,
                    status_code=existing.status_code,
                    media_type="application/json",
                    headers={"Idempotent-Replayed": "true"},
                )
            return _openai_error(
                409,
                "Idempotency-Key request is still in progress",
                "invalid_request_error",
                "idempotency_in_progress",
            )

        placeholder = IdempotencyRecord(
            api_key_id=api_key.id,
            idempotency_key=idempotency_key,
            request_fingerprint=fp,
            status_code=0,
            response_body="",
            completed=False,
        )
        db.add(placeholder)
        try:
            db.commit()
        except Exception:
            db.rollback()
            existing = db.execute(
                select(IdempotencyRecord).where(
                    IdempotencyRecord.api_key_id == api_key.id,
                    IdempotencyRecord.idempotency_key == idempotency_key,
                )
            ).scalar_one_or_none()
            if existing and existing.completed:
                return Response(
                    content=existing.response_body,
                    status_code=existing.status_code,
                    media_type="application/json",
                    headers={"Idempotent-Replayed": "true"},
                )
            return _openai_error(
                409,
                "Idempotency-Key request is still in progress",
                "invalid_request_error",
                "idempotency_in_progress",
            )

    decision = check_and_consume_quota(db, api_key)
    if not decision.allowed:
        body = {
            "error": {
                "message": decision.reason or "Quota exceeded",
                "type": "rate_limit_error",
                "param": None,
                "code": "quota_exceeded",
            }
        }
        if idempotency_key:
            _store_idempotent(db, api_key.id, idempotency_key, fp, 429, body)
        return _openai_error(
            429,
            decision.reason or "Quota exceeded",
            "rate_limit_error",
            "quota_exceeded",
        )

    try:
        routed = route_chat(
            model=payload.model,
            messages=payload.messages,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
        )
    except ProviderError as exc:
        body = {
            "error": {
                "message": str(exc),
                "type": "server_error",
                "param": None,
                "code": "provider_error",
            }
        }
        if idempotency_key:
            _store_idempotent(db, api_key.id, idempotency_key, fp, 502, body)
        return _openai_error(502, str(exc), "server_error", "provider_error")

    result = routed.result
    record_usage(
        db,
        api_key,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
    )
    db.commit()

    response = ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
        created=int(time.time()),
        model=result.model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content=result.content),
                finish_reason="stop",
            )
        ],
        usage=Usage(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.total_tokens,
        ),
        provider=result.provider,
        quota_warnings=decision.warnings,
    )
    body_dict = response.model_dump()
    if idempotency_key:
        _store_idempotent(db, api_key.id, idempotency_key, fp, 200, body_dict)

    headers: dict[str, str] = {}
    if decision.warnings:
        headers["X-Quota-Warning"] = "; ".join(decision.warnings)
    return JSONResponse(content=body_dict, headers=headers)


def _store_idempotent(
    db: Session,
    api_key_id: int,
    idempotency_key: str,
    fingerprint: str,
    status_code: int,
    body: dict[str, Any],
) -> None:
    record = db.execute(
        select(IdempotencyRecord).where(
            IdempotencyRecord.api_key_id == api_key_id,
            IdempotencyRecord.idempotency_key == idempotency_key,
        )
    ).scalar_one_or_none()
    payload = json.dumps(body)
    if record is None:
        record = IdempotencyRecord(
            api_key_id=api_key_id,
            idempotency_key=idempotency_key,
            request_fingerprint=fingerprint,
            status_code=status_code,
            response_body=payload,
            completed=True,
        )
        db.add(record)
    else:
        record.request_fingerprint = fingerprint
        record.status_code = status_code
        record.response_body = payload
        record.completed = True
    db.commit()
