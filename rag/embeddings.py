from __future__ import annotations

import hashlib
import math
import os
import re
from collections.abc import Iterable
from typing import Protocol, runtime_checkable

import httpx
import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9_]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


@runtime_checkable
class Embedder(Protocol):
    dim: int

    @property
    def model_name(self) -> str: ...

    def embed(self, text: str) -> np.ndarray: ...

    def embed_many(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Deterministic local embeddings (feature hashing) — offline, no model download.

    Produces L2-normalized float32 vectors suitable for cosine similarity / pgvector.
    """

    def __init__(self, dim: int = 384, ngram_max: int = 2) -> None:
        if dim < 32:
            raise ValueError("dim must be >= 32")
        self.dim = dim
        self.ngram_max = ngram_max

    @property
    def model_name(self) -> str:
        return f"hashing-v1-d{self.dim}-ng{self.ngram_max}"

    def _features(self, tokens: list[str]) -> Iterable[str]:
        for tok in tokens:
            yield tok
        if self.ngram_max >= 2:
            for i in range(len(tokens) - 1):
                yield f"{tokens[i]}_{tokens[i + 1]}"

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize(text)
        if not tokens:
            return vec
        for feat in self._features(tokens):
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def embed_many(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self.embed(t) for t in texts])


class OpenAICompatibleEmbedder:
    """Optional HTTP embeddings via an OpenAI-compatible `/embeddings` endpoint.

    Intended for low-cost / free-tier hosts (e.g. OpenRouter). Offline tests and
    the default RAG path keep using ``HashingEmbedder``.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        dim: int,
        timeout: float = 60.0,
    ) -> None:
        if not base_url.strip():
            raise ValueError("embedding base_url is required")
        if not api_key.strip():
            raise ValueError("embedding api_key is required")
        if not model.strip():
            raise ValueError("embedding model is required")
        if dim < 8:
            raise ValueError("dim must be >= 8")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.dim = dim
        self.timeout = timeout

    @property
    def model_name(self) -> str:
        return f"openai-compat:{self.model}"

    def _post_embeddings(self, texts: list[str]) -> list[list[float]]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.model, "input": texts}
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(
                    f"{self.base_url}/embeddings",
                    headers=headers,
                    json=payload,
                )
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Embedding request failed: {exc}") from exc
        if resp.status_code >= 400:
            raise RuntimeError(
                f"Embedding HTTP {resp.status_code}: {resp.text[:500]}"
            )
        data = resp.json()
        items = data.get("data") or []
        if len(items) != len(texts):
            raise RuntimeError(
                f"Embedding response size mismatch: got {len(items)}, "
                f"expected {len(texts)}"
            )
        # OpenAI-style responses may be unordered; sort by index when present.
        ordered = sorted(items, key=lambda row: int(row.get("index", 0)))
        vectors: list[list[float]] = []
        for row in ordered:
            emb = row.get("embedding")
            if not isinstance(emb, list) or not emb:
                raise RuntimeError("Embedding response missing vector data")
            vectors.append(emb)
        return vectors

    def _to_store_vector(self, values: list[float]) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float32)
        if arr.size == self.dim:
            return l2_normalize(arr)
        # Keep the vector store dimension stable if a host returns another size.
        out = np.zeros(self.dim, dtype=np.float32)
        n = min(self.dim, arr.size)
        out[:n] = arr[:n]
        return l2_normalize(out)

    def embed(self, text: str) -> np.ndarray:
        vectors = self._post_embeddings([text])
        return self._to_store_vector(vectors[0])

    def embed_many(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self._post_embeddings(texts)
        return np.vstack([self._to_store_vector(v) for v in vectors])


def create_embedder(
    *,
    backend: str | None = None,
    dim: int = 384,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> Embedder:
    """Factory: default hashing; optional OpenAI-compatible HTTP backend.

    If ``backend`` is ``openai_compatible`` / ``http`` but the API key is empty,
    falls back to hashing so offline CI and local demos keep working.
    """
    chosen = (backend or os.environ.get("RAG_EMBEDDING_BACKEND") or "hashing").strip().lower()
    if chosen in {"hashing", "hash", "local", ""}:
        return HashingEmbedder(dim=dim)
    if chosen in {"openai_compatible", "openai-compatible", "http"}:
        url = (base_url if base_url is not None else os.environ.get("RAG_EMBEDDING_BASE_URL", "")).strip()
        key = (api_key if api_key is not None else os.environ.get("RAG_EMBEDDING_API_KEY", "")).strip()
        mdl = (
            model
            if model is not None
            else os.environ.get(
                "RAG_EMBEDDING_MODEL",
                "openai/text-embedding-3-small",
            )
        ).strip()
        if not key or not url:
            # Soft fallback: keep demos/tests offline-friendly.
            return HashingEmbedder(dim=dim)
        return OpenAICompatibleEmbedder(
            base_url=url,
            api_key=key,
            model=mdl,
            dim=dim,
        )
    raise ValueError(
        f"Unknown RAG_EMBEDDING_BACKEND={chosen!r}; "
        "use 'hashing' (default) or 'openai_compatible'"
    )


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def vector_to_bytes(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def bytes_to_vector(data: bytes, dim: int) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.float32)
    if arr.size != dim:
        # Pad / truncate for forward compatibility in tests.
        out = np.zeros(dim, dtype=np.float32)
        n = min(dim, arr.size)
        out[:n] = arr[:n]
        norm = float(np.linalg.norm(out))
        if norm > 0:
            out /= norm
        return out
    return arr.copy()


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm == 0 or math.isclose(norm, 1.0, abs_tol=1e-6):
        return vec.astype(np.float32, copy=True)
    return (vec / norm).astype(np.float32)
