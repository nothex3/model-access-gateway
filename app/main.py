from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import __version__
from app.db import init_db
from app.routers import chat, keys, stats
from app.schemas import HealthResponse


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="LLM Gateway",
    description="OpenAI-compatible LLM gateway with API keys, RPM/RPD quotas, routing, and metering.",
    version=__version__,
    lifespan=lifespan,
)

app.include_router(keys.router)
app.include_router(chat.router)
app.include_router(stats.router)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "llm-gateway",
        "docs": "/docs",
        "health": "/health",
        "chat": "/v1/chat/completions",
    }
