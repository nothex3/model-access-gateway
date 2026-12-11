from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9_]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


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
