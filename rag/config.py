from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class RagSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    rag_database_url: str = "sqlite:///./data/rag.db"
    rag_corpus_dir: str = "docs/corpus"
    rag_embedding_dim: int = 384
    rag_embedding_backend: str = "hashing"  # hashing | openai_compatible
    rag_embedding_base_url: str = ""  # e.g. https://openrouter.ai/api/v1
    rag_embedding_api_key: str = ""
    rag_embedding_model: str = "openai/text-embedding-3-small"
    rag_top_k: int = 4
    rag_chunk_max_chars: int = 700
    rag_chunk_overlap: int = 80

    gateway_base_url: str = "http://127.0.0.1:8000"
    gateway_api_key: str = ""
    gateway_admin_token: str = "dev-admin-token"
    gateway_model: str = "stub-chat"

    rag_host: str = "0.0.0.0"
    rag_port: int = 8100


@lru_cache
def get_rag_settings() -> RagSettings:
    return RagSettings()
