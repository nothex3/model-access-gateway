from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from rag.embeddings import HashingEmbedder
from rag.gateway_client import GatewayClient
from rag.service import RagService
from rag.store import VectorStore

CORPUS = Path(__file__).resolve().parents[1] / "docs" / "corpus"


class FakeGateway(GatewayClient):
    def __init__(self) -> None:
        super().__init__(base_url="http://fake", api_key="k")
        self.calls: list[dict[str, Any]] = []

    def chat_completions(self, **kwargs):  # type: ignore[override]
        self.calls.append(kwargs)
        user = kwargs["messages"][-1]["content"]
        return {
            "model": kwargs.get("model", "stub-chat"),
            "provider": "stub",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": f"[stub:stub-chat] {user}",
                    }
                }
            ],
        }


@pytest.fixture()
def rag_with_fake_gateway(tmp_path: Path) -> tuple[RagService, FakeGateway]:
    store = VectorStore(f"sqlite:///{tmp_path / 'rag.db'}", embedding_dim=128)
    embedder = HashingEmbedder(dim=128)
    gateway = FakeGateway()
    service = RagService(store, embedder, gateway, top_k=3, model="stub-chat")
    service.ingest_corpus(CORPUS, clear=True)
    return service, gateway


def test_ask_calls_gateway_with_context(rag_with_fake_gateway):
    service, gateway = rag_with_fake_gateway
    result = service.ask("What is a change request in ITSM?")
    assert gateway.calls, "gateway chat_completions must be called"
    assert "Context:" in gateway.calls[0]["messages"][-1]["content"]
    assert result.answer.startswith("[stub:stub-chat]")
    assert result.sources
    paths = {s["document_path"] for s in result.sources}
    assert "simpleone-change-requests.md" in paths
