from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rag.embeddings import HashingEmbedder, cosine_similarity
from rag.gateway_client import GatewayClient
from rag.service import RagService
from rag.store import VectorStore

CORPUS = Path(__file__).resolve().parents[1] / "docs" / "corpus"


@pytest.fixture()
def rag_service(tmp_path: Path) -> RagService:
    db_url = f"sqlite:///{tmp_path / 'rag-test.db'}"
    store = VectorStore(db_url, embedding_dim=128)
    embedder = HashingEmbedder(dim=128)
    gateway = GatewayClient(base_url="http://127.0.0.1:9", api_key="unused")
    return RagService(store, embedder, gateway, top_k=3)


def test_hashing_embedder_normalized_and_deterministic():
    emb = HashingEmbedder(dim=64)
    a = emb.embed("FastAPI Depends dependency injection")
    b = emb.embed("FastAPI Depends dependency injection")
    c = emb.embed("completely unrelated gardening tips")
    assert a.shape == (64,)
    assert np.allclose(a, b)
    assert abs(float(np.linalg.norm(a)) - 1.0) < 1e-5
    assert cosine_similarity(a, c) < cosine_similarity(a, b)


def test_ingest_corpus_counts(rag_service: RagService):
    result = rag_service.ingest_corpus(CORPUS, clear=True)
    assert result["documents"] == 10
    assert result["chunks"] >= 10
    assert rag_service.store.count_documents() == 10
    assert rag_service.store.count_chunks() == result["chunks"]


def test_retrieve_incident_question(rag_service: RagService):
    rag_service.ingest_corpus(CORPUS, clear=True)
    hits = rag_service.retrieve(
        "What is an incident in IT service management?", top_k=3
    )
    assert hits
    paths = {h.document_path for h in hits}
    assert "simpleone-incident-basics.md" in paths


def test_retrieve_fastapi_depends(rag_service: RagService):
    rag_service.ingest_corpus(CORPUS, clear=True)
    hits = rag_service.retrieve(
        "How does FastAPI dependency injection with Depends work?", top_k=3
    )
    assert hits
    paths = {h.document_path for h in hits}
    assert "fastapi-dependency-injection.md" in paths


def test_reingest_replaces_chunks(rag_service: RagService):
    first = rag_service.ingest_corpus(CORPUS, clear=True)
    second = rag_service.ingest_corpus(CORPUS, clear=True)
    assert first["chunks"] == second["chunks"]
    assert rag_service.store.count_chunks() == second["chunks"]
