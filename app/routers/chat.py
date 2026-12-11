from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, Depends, Header, Response
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import db as db_module
from app.db import get_db
from app.keys import resolve_api_key
from app.metering import record_usage
from app.models import ApiKey, IdempotencyRecord
from app.providers import ProviderError
from app.quotas import check_and_consume_quota
from app.routing import route_chat, route_chat_stream
from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionChunkDelta,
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


def _sse_data(payload: dict[str, Any] | str) -> str:
    if isinstance(payload, str):
        return f"data: {payload}\n\n"
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _chunk_event(
    *,
    completion_id: str,
    created: int,
    model: str,
    provider: str | None,
    delta_role: str | None = None,
    delta_content: str | None = None,
    finish_reason: str | None = None,
    usage: Usage | None = None,
) -> dict[str, Any]:
    delta = ChatCompletionChunkDelta()
    if delta_role is not None:
        delta.role = delta_role
    if delta_content is not None:
        delta.content = delta_content
    chunk = ChatCompletionChunk(
        id=completion_id,
        created=created,
        model=model,
        choices=[
            ChatCompletionChunkChoice(
                index=0,
                delta=delta,
                finish_reason=finish_reason,
            )
        ],
        usage=usage,
        provider=provider,
    )
    return chunk.model_dump(exclude_none=True)


def _completion_body_from_stream(
    *,
    completion_id: str,
    created: int,
    model: str,
    content: str,
    provider: str | None,
    prompt_tokens: int,
    completion_tokens: int,
    quota_warnings: list[str],
) -> dict[str, Any]:
    response = ChatCompletionResponse(
        id=completion_id,
        created=created,
        model=model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content=content),
                finish_reason="stop",
            )
        ],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
        provider=provider,
        quota_warnings=quota_warnings,
    )
    return response.model_dump()


def _idempotent_replay(existing: IdempotencyRecord, *, stream: bool) -> Response:
    headers = {"Idempotent-Replayed": "true"}
    # Successful stream completions replay as SSE; errors stay JSON with original status.
    if stream and existing.status_code < 400:
        return StreamingResponse(
            _replay_stream_from_stored(existing.response_body),
            media_type="text/event-stream",
            headers=headers,
        )
    return Response(
        content=existing.response_body,
        status_code=existing.status_code,
        media_type="application/json",
        headers=headers,
    )


def _replay_stream_from_stored(stored_json: str) -> Iterator[str]:
    """Re-emit a stored chat.completion as SSE chunks (idempotent stream replay)."""
    data = json.loads(stored_json)
    completion_id = str(data.get("id") or f"chatcmpl-{uuid.uuid4().hex[:24]}")
    created = int(data.get("created") or time.time())
    model = str(data.get("model") or "unknown")
    provider = data.get("provider")
    choices = data.get("choices") or []
    message = (choices[0].get("message") if choices else {}) or {}
    content = str(message.get("content") or "")
    usage_raw = data.get("usage") or {}
    prompt_tokens = int(usage_raw.get("prompt_tokens") or 0)
    completion_tokens = int(usage_raw.get("completion_tokens") or 0)

    # Keep replay compact: role+content, then stop+usage, then [DONE].
    yield _sse_data(
        _chunk_event(
            completion_id=completion_id,
            created=created,
            model=model,
            provider=provider,
            delta_role="assistant",
            delta_content=content,
        )
    )
    usage = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    yield _sse_data(
        _chunk_event(
            completion_id=completion_id,
            created=created,
            model=model,
            provider=provider,
            finish_reason="stop",
            usage=usage,
        )
    )
    yield _sse_data("[DONE]")


def _stream_chat_events(
    *,
    api_key_id: int,
    payload: ChatCompletionRequest,
    completion_id: str,
    created: int,
    idempotency_key: str | None,
    fingerprint: str,
    quota_warnings: list[str],
) -> Iterator[str]:
    assembled = ""
    model_name = payload.model or "stub-chat"
    provider_name: str | None = None
    prompt_tokens = 0
    completion_tokens = 0
    finished = False

    try:
        for chunk in route_chat_stream(
            model=payload.model,
            messages=payload.messages,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
        ):
            model_name = chunk.model
            provider_name = chunk.provider
            if chunk.delta_content:
                assembled += chunk.delta_content
            if chunk.prompt_tokens is not None:
                prompt_tokens = chunk.prompt_tokens
            if chunk.completion_tokens is not None:
                completion_tokens = chunk.completion_tokens

            usage = None
            if chunk.finish_reason and (
                chunk.prompt_tokens is not None or chunk.completion_tokens is not None
            ):
                usage = Usage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                )

            # Skip empty metering-only frames without finish.
            if (
                chunk.delta_role is None
                and chunk.delta_content is None
                and not chunk.finish_reason
            ):
                continue

            yield _sse_data(
                _chunk_event(
                    completion_id=completion_id,
                    created=created,
                    model=model_name,
                    provider=provider_name,
                    delta_role=chunk.delta_role,
                    delta_content=chunk.delta_content,
                    finish_reason=chunk.finish_reason,
                    usage=usage,
                )
            )
            if chunk.finish_reason:
                finished = True

        if not finished:
            if prompt_tokens == 0 and completion_tokens == 0:
                prompt_tokens = max(1, len(assembled) // 16)
                completion_tokens = max(1, len(assembled) // 4)
            usage = Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            )
            yield _sse_data(
                _chunk_event(
                    completion_id=completion_id,
                    created=created,
                    model=model_name,
                    provider=provider_name,
                    finish_reason="stop",
                    usage=usage,
                )
            )
        elif prompt_tokens == 0 and completion_tokens == 0:
            prompt_tokens = max(1, len(assembled) // 16)
            completion_tokens = max(1, len(assembled) // 4)

        body = _completion_body_from_stream(
            completion_id=completion_id,
            created=created,
            model=model_name,
            content=assembled,
            provider=provider_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            quota_warnings=quota_warnings,
        )
        _finalize_stream_side_effects(
            api_key_id=api_key_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            idempotency_key=idempotency_key,
            fingerprint=fingerprint,
            status_code=200,
            body=body,
        )
        yield _sse_data("[DONE]")
    except ProviderError as exc:
        err_body = {
            "error": {
                "message": str(exc),
                "type": "server_error",
                "param": None,
                "code": "provider_error",
            }
        }
        _finalize_stream_side_effects(
            api_key_id=api_key_id,
            prompt_tokens=0,
            completion_tokens=0,
            idempotency_key=idempotency_key,
            fingerprint=fingerprint,
            status_code=502,
            body=err_body,
            record_tokens=False,
        )
        # OpenAI-compatible clients often expect an error event on the stream.
        yield _sse_data(err_body)
        yield _sse_data("[DONE]")


def _finalize_stream_side_effects(
    *,
    api_key_id: int,
    prompt_tokens: int,
    completion_tokens: int,
    idempotency_key: str | None,
    fingerprint: str,
    status_code: int,
    body: dict[str, Any],
    record_tokens: bool = True,
) -> None:
    """Meter + complete idempotency after the stream generator runs (fresh DB session)."""
    # Use db_module.SessionLocal so tests that swap the engine/session factory are honored.
    db = db_module.SessionLocal()
    try:
        api_key = db.get(ApiKey, api_key_id)
        if api_key is not None and record_tokens:
            record_usage(
                db,
                api_key,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
        if idempotency_key:
            _store_idempotent(
                db, api_key_id, idempotency_key, fingerprint, status_code, body
            )
        else:
            db.commit()
    finally:
        db.close()


@router.post("/chat/completions")
def chat_completions(
    payload: ChatCompletionRequest,
    db: Session = Depends(get_db),
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
    x_client_id: str | None = Header(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> Response:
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
                return _idempotent_replay(existing, stream=bool(payload.stream))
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
                return _idempotent_replay(existing, stream=bool(payload.stream))
            return _openai_error(
                409,
                "Idempotency-Key request is still in progress",
                "invalid_request_error",
                "idempotency_in_progress",
            )

    # Quota is consumed before the stream (or non-stream provider call) starts.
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

    headers: dict[str, str] = {}
    if decision.warnings:
        headers["X-Quota-Warning"] = "; ".join(decision.warnings)

    if payload.stream:
        # Persist quota consumption before any SSE bytes are written.
        db.commit()
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        return StreamingResponse(
            _stream_chat_events(
                api_key_id=api_key.id,
                payload=payload,
                completion_id=completion_id,
                created=created,
                idempotency_key=idempotency_key,
                fingerprint=fp,
                quota_warnings=list(decision.warnings),
            ),
            media_type="text/event-stream",
            headers={
                **headers,
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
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
