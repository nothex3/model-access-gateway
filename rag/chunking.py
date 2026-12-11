from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    document_path: str
    document_title: str
    chunk_index: int
    content: str


def _split_paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text.strip())
    return [p.strip() for p in parts if p.strip()]


def chunk_markdown(
    text: str,
    *,
    document_path: str,
    document_title: str,
    max_chars: int = 700,
    overlap_chars: int = 80,
) -> list[Chunk]:
    """Split markdown into overlapping character windows on paragraph boundaries."""
    paragraphs = _split_paragraphs(text)
    if not paragraphs:
        return []

    windows: list[str] = []
    current = ""
    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            windows.append(current)
        if len(para) <= max_chars:
            current = para
        else:
            # Hard-split very long paragraphs.
            start = 0
            while start < len(para):
                end = min(start + max_chars, len(para))
                windows.append(para[start:end].strip())
                if end >= len(para):
                    break
                start = max(0, end - overlap_chars)
            current = ""
    if current:
        windows.append(current)

    # Apply overlap between consecutive windows when merging left context.
    chunks: list[Chunk] = []
    for idx, window in enumerate(windows):
        content = window
        if idx > 0 and overlap_chars > 0:
            prev_tail = windows[idx - 1][-overlap_chars:]
            if prev_tail not in content:
                content = f"{prev_tail}\n{content}".strip()
        chunks.append(
            Chunk(
                document_path=document_path,
                document_title=document_title,
                chunk_index=idx,
                content=content,
            )
        )
    return chunks


def title_from_markdown(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return fallback
