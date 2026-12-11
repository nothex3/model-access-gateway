from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class SourceInfo(BaseModel):
    document_path: str
    document_title: str
    chunk_index: int
    score: float
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceInfo]
    model: str
    provider: str | None = None


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    corpus_dir: str
    embedding_model: str
    store: dict[str, Any]


class RagHealthResponse(BaseModel):
    status: str
    version: str
    store: dict[str, Any]
    gateway_base_url: str
