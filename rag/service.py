from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rag.chunking import chunk_markdown, title_from_markdown
from rag.embeddings import HashingEmbedder, tokenize
from rag.gateway_client import GatewayClient
from rag.store import RetrievedChunk, VectorStore

SYSTEM_PROMPT = (
    "You are a documentation assistant. Answer using ONLY the provided context. "
    "If the context is insufficient, say you do not know. "
    "Cite document titles when helpful."
)


@dataclass
class AskResult:
    answer: str
    sources: list[dict]
    model: str
    provider: str | None
    retrieved: list[RetrievedChunk]


class RagService:
    def __init__(
        self,
        store: VectorStore,
        embedder: HashingEmbedder,
        gateway: GatewayClient,
        *,
        top_k: int = 4,
        model: str = "stub-chat",
        chunk_max_chars: int = 700,
        chunk_overlap: int = 80,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.gateway = gateway
        self.top_k = top_k
        self.model = model
        self.chunk_max_chars = chunk_max_chars
        self.chunk_overlap = chunk_overlap

    def ingest_corpus(self, corpus_dir: str | Path, *, clear: bool = True) -> dict:
        root = Path(corpus_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"Corpus directory not found: {root}")
        files = sorted(
            p for p in root.glob("*.md") if p.name.lower() != "readme.md"
        )
        if clear:
            self.store.clear()

        docs = 0
        chunks_total = 0
        for path in files:
            text = path.read_text(encoding="utf-8")
            title = title_from_markdown(text, fallback=path.stem)
            rel = path.name
            self.store.upsert_document(path=rel, title=title, content=text)
            pieces = chunk_markdown(
                text,
                document_path=rel,
                document_title=title,
                max_chars=self.chunk_max_chars,
                overlap_chars=self.chunk_overlap,
            )
            payload = []
            for piece in pieces:
                payload.append(
                    {
                        "document_path": piece.document_path,
                        "document_title": piece.document_title,
                        "chunk_index": piece.chunk_index,
                        "content": piece.content,
                        "embedding": self.embedder.embed(piece.content),
                        "embedding_model": self.embedder.model_name,
                    }
                )
            chunks_total += self.store.add_chunks(payload)
            docs += 1

        return {
            "documents": docs,
            "chunks": chunks_total,
            "corpus_dir": str(root),
            "embedding_model": self.embedder.model_name,
            "store": self.store.stats(),
        }

    def retrieve(self, question: str, *, top_k: int | None = None) -> list[RetrievedChunk]:
        k = top_k or self.top_k
        # Over-fetch then lightly re-rank with lexical overlap (hybrid).
        pool = self.store.search(self.embedder.embed(question), top_k=max(k * 4, 12))
        q_tokens = set(tokenize(question))
        ranked: list[RetrievedChunk] = []
        for ch in pool:
            content_tokens = set(tokenize(ch.content + " " + ch.document_title))
            overlap = len(q_tokens & content_tokens)
            lexical = overlap / max(1, len(q_tokens))
            score = 0.75 * ch.score + 0.25 * lexical
            ranked.append(
                RetrievedChunk(
                    id=ch.id,
                    document_path=ch.document_path,
                    document_title=ch.document_title,
                    chunk_index=ch.chunk_index,
                    content=ch.content,
                    score=score,
                )
            )
        ranked.sort(key=lambda c: c.score, reverse=True)
        return ranked[:k]

    def build_messages(
        self, question: str, retrieved: list[RetrievedChunk]
    ) -> list[dict[str, str]]:
        context_blocks = []
        for i, ch in enumerate(retrieved, start=1):
            context_blocks.append(
                f"[{i}] ({ch.document_title} — {ch.document_path})\n{ch.content}"
            )
        context = "\n\n".join(context_blocks) if context_blocks else "(no context retrieved)"
        user = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer based on the context above."
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]

    def ask(self, question: str, *, top_k: int | None = None) -> AskResult:
        retrieved = self.retrieve(question, top_k=top_k)
        messages = self.build_messages(question, retrieved)
        raw = self.gateway.chat_completions(
            messages=messages,
            model=self.model,
            temperature=0.0,
        )
        answer = ""
        choices = raw.get("choices") or []
        if choices:
            answer = str(choices[0].get("message", {}).get("content") or "")
        sources = [
            {
                "document_path": c.document_path,
                "document_title": c.document_title,
                "chunk_index": c.chunk_index,
                "score": round(c.score, 4),
                "excerpt": c.content[:240],
            }
            for c in retrieved
        ]
        return AskResult(
            answer=answer,
            sources=sources,
            model=str(raw.get("model") or self.model),
            provider=raw.get("provider"),
            retrieved=retrieved,
        )
