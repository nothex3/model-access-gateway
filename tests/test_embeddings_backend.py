from __future__ import annotations

import json
from typing import Any

import httpx
import numpy as np
import pytest

from rag.embeddings import (
    HashingEmbedder,
    OpenAICompatibleEmbedder,
    create_embedder,
)


def test_create_embedder_defaults_to_hashing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAG_EMBEDDING_BACKEND", raising=False)
    emb = create_embedder(dim=64)
    assert isinstance(emb, HashingEmbedder)
    assert emb.dim == 64


def test_create_embedder_falls_back_without_http_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAG_EMBEDDING_API_KEY", raising=False)
    emb = create_embedder(
        backend="openai_compatible",
        dim=32,
        base_url="https://example.test/v1",
        api_key="",
        model="demo-embed",
    )
    assert isinstance(emb, HashingEmbedder)


def test_openai_compatible_embedder_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/embeddings")
        body = json.loads(request.content.decode())
        assert body["model"] == "demo-embed"
        assert body["input"] == ["hello embeddings"]
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "index": 0,
                        "embedding": [0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    }
                ]
            },
        )

    original_client = httpx.Client

    def client_factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(handler)
        return original_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)

    emb = OpenAICompatibleEmbedder(
        base_url="https://example.test/v1",
        api_key="emb-key",
        model="demo-embed",
        dim=8,
    )
    vec = emb.embed("hello embeddings")
    assert vec.shape == (8,)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5
    # 3-4-5 triangle → unit vector [0, 0.6, 0.8, 0, ...]
    expected = np.array([0.0, 0.6, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    assert np.allclose(vec, expected)
    assert emb.model_name.startswith("openai-compat:")
