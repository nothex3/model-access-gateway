from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from rag import __version__
from rag.bootstrap import ensure_gateway_api_key
from rag.config import get_rag_settings
from rag.embeddings import create_embedder
from rag.gateway_client import GatewayClient
from rag.schemas import AskRequest, AskResponse, IngestResponse, RagHealthResponse, SourceInfo
from rag.service import RagService
from rag.store import VectorStore

_service: RagService | None = None


def get_service() -> RagService:
    if _service is None:
        raise RuntimeError("RAG service not initialized")
    return _service


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _service
    settings = get_rag_settings()
    store = VectorStore(
        settings.rag_database_url, embedding_dim=settings.rag_embedding_dim
    )
    embedder = create_embedder(
        backend=settings.rag_embedding_backend,
        dim=settings.rag_embedding_dim,
        base_url=settings.rag_embedding_base_url,
        api_key=settings.rag_embedding_api_key,
        model=settings.rag_embedding_model,
    )
    api_key = ensure_gateway_api_key(
        base_url=settings.gateway_base_url,
        admin_token=settings.gateway_admin_token,
        existing_key=settings.gateway_api_key,
    )
    gateway = GatewayClient(base_url=settings.gateway_base_url, api_key=api_key)
    _service = RagService(
        store,
        embedder,
        gateway,
        top_k=settings.rag_top_k,
        model=settings.gateway_model,
        chunk_max_chars=settings.rag_chunk_max_chars,
        chunk_overlap=settings.rag_chunk_overlap,
    )
    yield
    _service = None


app = FastAPI(
    title="RAG Assistant (via LLM Gateway)",
    description=(
        "Retrieves context from a vendored public docs corpus and calls chat "
        "completions only through the OpenAI-compatible model-access-gateway."
    ),
    version=__version__,
    lifespan=lifespan,
)


@app.get("/health", response_model=RagHealthResponse)
def health() -> RagHealthResponse:
    settings = get_rag_settings()
    service = get_service()
    return RagHealthResponse(
        status="ok",
        version=__version__,
        store=service.store.stats(),
        gateway_base_url=settings.gateway_base_url,
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest(clear: bool = True) -> IngestResponse:
    settings = get_rag_settings()
    try:
        result = get_service().ingest_corpus(settings.rag_corpus_dir, clear=clear)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IngestResponse(**result)


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    try:
        result = get_service().ask(payload.question, top_k=payload.top_k)
    except Exception as exc:  # noqa: BLE001 — surface gateway/http errors
        raise HTTPException(status_code=502, detail=f"Gateway/ask failed: {exc}") from exc
    return AskResponse(
        answer=result.answer,
        sources=[SourceInfo(**s) for s in result.sources],
        model=result.model,
        provider=result.provider,
    )


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "rag-assistant",
        "docs": "/docs",
        "health": "/health",
        "ask": "/ask",
        "ingest": "/ingest",
    }
