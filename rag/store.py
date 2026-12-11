from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import (
    LargeBinary,
    String,
    Text,
    create_engine,
    delete,
    select,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from rag.embeddings import bytes_to_vector, cosine_similarity, vector_to_bytes


class RagBase(DeclarativeBase):
    pass


class RagDocument(RagBase):
    __tablename__ = "rag_documents"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    path: Mapped[str] = mapped_column(String(512), unique=True, index=True)
    title: Mapped[str] = mapped_column(String(512))
    content: Mapped[str] = mapped_column(Text)


class RagChunkRow(RagBase):
    __tablename__ = "rag_chunks"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    document_path: Mapped[str] = mapped_column(String(512), index=True)
    document_title: Mapped[str] = mapped_column(String(512))
    chunk_index: Mapped[int] = mapped_column()
    content: Mapped[str] = mapped_column(Text)
    # Float32 embedding bytes; pgvector path also keeps a parallel vector column via raw SQL.
    embedding: Mapped[bytes] = mapped_column(LargeBinary)
    embedding_model: Mapped[str] = mapped_column(String(128))
    embedding_dim: Mapped[int] = mapped_column()


@dataclass(frozen=True)
class RetrievedChunk:
    id: int
    document_path: str
    document_title: str
    chunk_index: int
    content: str
    score: float


class VectorStore:
    """Document/chunk store with cosine retrieval.

    - Postgres + pgvector: uses `embedding_vec vector(dim)` when extension is available.
    - SQLite / fallback: numpy cosine over stored float32 blobs (tests & offline).
    """

    def __init__(self, database_url: str, *, embedding_dim: int = 384) -> None:
        self.database_url = database_url
        self.embedding_dim = embedding_dim
        self._is_postgres = database_url.startswith("postgresql")
        self._use_pgvector = False
        connect_args: dict[str, Any] = {}
        if database_url.startswith("sqlite"):
            connect_args = {"check_same_thread": False}
            if database_url.startswith("sqlite:///"):
                path = database_url.removeprefix("sqlite:///")
                if path and path != ":memory:" and not path.startswith(":memory:"):
                    Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.engine: Engine = create_engine(
            database_url, connect_args=connect_args, pool_pre_ping=True
        )
        self.SessionLocal = sessionmaker(
            bind=self.engine, autocommit=False, autoflush=False
        )
        self._init_schema()

    def _init_schema(self) -> None:
        RagBase.metadata.create_all(bind=self.engine)
        if not self._is_postgres:
            return
        with self.engine.begin() as conn:
            try:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                conn.execute(
                    text(
                        f"""
                        ALTER TABLE rag_chunks
                        ADD COLUMN IF NOT EXISTS embedding_vec vector({self.embedding_dim})
                        """
                    )
                )
                self._use_pgvector = True
            except Exception:
                # Extension unavailable — numpy fallback still works via embedding blob.
                self._use_pgvector = False

    def session(self) -> Session:
        return self.SessionLocal()

    def clear(self) -> None:
        with self.session() as db:
            db.execute(delete(RagChunkRow))
            db.execute(delete(RagDocument))
            db.commit()

    def upsert_document(self, *, path: str, title: str, content: str) -> None:
        with self.session() as db:
            existing = db.execute(
                select(RagDocument).where(RagDocument.path == path)
            ).scalar_one_or_none()
            if existing is None:
                db.add(RagDocument(path=path, title=title, content=content))
            else:
                existing.title = title
                existing.content = content
            db.execute(delete(RagChunkRow).where(RagChunkRow.document_path == path))
            db.commit()

    def add_chunks(
        self,
        chunks: list[dict[str, Any]],
    ) -> int:
        """Insert chunk dicts with keys: document_path, document_title, chunk_index,
        content, embedding (np.ndarray), embedding_model.
        """
        if not chunks:
            return 0
        with self.session() as db:
            for ch in chunks:
                vec = np.asarray(ch["embedding"], dtype=np.float32)
                row = RagChunkRow(
                    document_path=ch["document_path"],
                    document_title=ch["document_title"],
                    chunk_index=int(ch["chunk_index"]),
                    content=ch["content"],
                    embedding=vector_to_bytes(vec),
                    embedding_model=ch["embedding_model"],
                    embedding_dim=int(vec.shape[0]),
                )
                db.add(row)
                db.flush()
                if self._use_pgvector:
                    literal = "[" + ",".join(f"{float(x):.8f}" for x in vec.tolist()) + "]"
                    db.execute(
                        text(
                            "UPDATE rag_chunks SET embedding_vec = CAST(:v AS vector) "
                            "WHERE id = :id"
                        ),
                        {"v": literal, "id": row.id},
                    )
            db.commit()
        return len(chunks)

    def count_chunks(self) -> int:
        with self.session() as db:
            return int(db.execute(text("SELECT COUNT(*) FROM rag_chunks")).scalar_one())

    def count_documents(self) -> int:
        with self.session() as db:
            return int(
                db.execute(text("SELECT COUNT(*) FROM rag_documents")).scalar_one()
            )

    def search(self, query_vec: np.ndarray, *, top_k: int = 5) -> list[RetrievedChunk]:
        q = np.asarray(query_vec, dtype=np.float32)
        if self._use_pgvector:
            return self._search_pgvector(q, top_k=top_k)
        return self._search_numpy(q, top_k=top_k)

    def _search_pgvector(self, query_vec: np.ndarray, *, top_k: int) -> list[RetrievedChunk]:
        literal = "[" + ",".join(f"{float(x):.8f}" for x in query_vec.tolist()) + "]"
        sql = text(
            """
            SELECT id, document_path, document_title, chunk_index, content,
                   1 - (embedding_vec <=> CAST(:q AS vector)) AS score
            FROM rag_chunks
            WHERE embedding_vec IS NOT NULL
            ORDER BY embedding_vec <=> CAST(:q AS vector)
            LIMIT :k
            """
        )
        with self.session() as db:
            rows = db.execute(sql, {"q": literal, "k": top_k}).mappings().all()
        return [
            RetrievedChunk(
                id=int(r["id"]),
                document_path=r["document_path"],
                document_title=r["document_title"],
                chunk_index=int(r["chunk_index"]),
                content=r["content"],
                score=float(r["score"]),
            )
            for r in rows
        ]

    def _search_numpy(self, query_vec: np.ndarray, *, top_k: int) -> list[RetrievedChunk]:
        with self.session() as db:
            rows = db.execute(select(RagChunkRow)).scalars().all()
        scored: list[RetrievedChunk] = []
        for row in rows:
            vec = bytes_to_vector(row.embedding, self.embedding_dim)
            score = cosine_similarity(query_vec, vec)
            scored.append(
                RetrievedChunk(
                    id=row.id,
                    document_path=row.document_path,
                    document_title=row.document_title,
                    chunk_index=row.chunk_index,
                    content=row.content,
                    score=score,
                )
            )
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]

    def stats(self) -> dict[str, Any]:
        return {
            "documents": self.count_documents(),
            "chunks": self.count_chunks(),
            "embedding_dim": self.embedding_dim,
            "backend": "pgvector" if self._use_pgvector else "numpy-cosine",
            "database_url_scheme": self.database_url.split(":", 1)[0],
        }
