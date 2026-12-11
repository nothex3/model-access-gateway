#!/usr/bin/env python3
"""Ingest the sample markdown corpus into the RAG vector store.

Usage:
  python -m rag.ingest_cli
  python -m rag.ingest_cli --corpus docs/corpus --database-url sqlite:///./data/rag.db
"""

from __future__ import annotations

import argparse
import json
import sys

from rag.config import get_rag_settings
from rag.embeddings import create_embedder
from rag.gateway_client import GatewayClient
from rag.service import RagService
from rag.store import VectorStore


def main(argv: list[str] | None = None) -> int:
    settings = get_rag_settings()
    parser = argparse.ArgumentParser(description="Ingest RAG corpus")
    parser.add_argument("--corpus", default=settings.rag_corpus_dir)
    parser.add_argument("--database-url", default=settings.rag_database_url)
    parser.add_argument("--embedding-dim", type=int, default=settings.rag_embedding_dim)
    parser.add_argument("--no-clear", action="store_true", help="Do not wipe existing chunks")
    args = parser.parse_args(argv)

    store = VectorStore(args.database_url, embedding_dim=args.embedding_dim)
    embedder = create_embedder(
        backend=settings.rag_embedding_backend,
        dim=args.embedding_dim,
        base_url=settings.rag_embedding_base_url,
        api_key=settings.rag_embedding_api_key,
        model=settings.rag_embedding_model,
    )
    # Gateway is unused during ingest; pass a placeholder client.
    gateway = GatewayClient(base_url=settings.gateway_base_url, api_key="unused")
    service = RagService(
        store,
        embedder,
        gateway,
        top_k=settings.rag_top_k,
        model=settings.gateway_model,
        chunk_max_chars=settings.rag_chunk_max_chars,
        chunk_overlap=settings.rag_chunk_overlap,
    )
    result = service.ingest_corpus(args.corpus, clear=not args.no_clear)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
