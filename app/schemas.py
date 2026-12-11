from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class CreateKeyRequest(BaseModel):
    client_id: str = Field(..., min_length=1, max_length=128)
    label: str | None = None
    expires_at: datetime | None = None
    rpm_limit: int | None = Field(default=None, ge=1)
    rpd_limit: int | None = Field(default=None, ge=1)
    quota_mode: Literal["hard", "warn"] | None = None
    bound_client_id: str | None = Field(
        default=None,
        description="If set, requests must send matching X-Client-Id header",
    )


class CreateKeyResponse(BaseModel):
    id: int
    api_key: str
    key_prefix: str
    client_id: str
    label: str | None
    expires_at: datetime | None
    rpm_limit: int
    rpd_limit: int
    quota_mode: str
    bound_client_id: str | None
    created_at: datetime


class KeyInfo(BaseModel):
    id: int
    key_prefix: str
    client_id: str
    label: str | None
    expires_at: datetime | None
    revoked_at: datetime | None
    rpm_limit: int
    rpd_limit: int
    quota_mode: str
    bound_client_id: str | None
    created_at: datetime
    active: bool


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    temperature: float | None = 1.0
    max_tokens: int | None = None
    stream: bool | None = False
    user: str | None = None


class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: str = "stop"


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: Usage
    provider: str | None = None
    quota_warnings: list[str] = Field(default_factory=list)


class ChatCompletionChunkDelta(BaseModel):
    role: str | None = None
    content: str | None = None


class ChatCompletionChunkChoice(BaseModel):
    index: int = 0
    delta: ChatCompletionChunkDelta
    finish_reason: str | None = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChatCompletionChunkChoice]
    usage: Usage | None = None
    provider: str | None = None


class StatsResponse(BaseModel):
    key_id: int
    key_prefix: str
    client_id: str
    request_count: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    last_request_at: datetime | None
    rpm_limit: int
    rpd_limit: int
    quota_mode: str
    current_minute_count: int
    current_day_count: int


class ErrorDetail(BaseModel):
    message: str
    type: str
    code: str | None = None
    param: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


class HealthResponse(BaseModel):
    status: str
    version: str
    details: dict[str, Any] = Field(default_factory=dict)
