from __future__ import annotations

from rag.chunking import chunk_markdown, title_from_markdown


def test_title_from_markdown():
    text = "# Hello World\n\nBody text."
    assert title_from_markdown(text, fallback="x") == "Hello World"
    assert title_from_markdown("no heading", fallback="fb") == "fb"


def test_chunk_markdown_splits_long_doc():
    paras = [f"Paragraph {i} with enough content to fill space." for i in range(12)]
    text = "# Title\n\n" + "\n\n".join(paras)
    chunks = chunk_markdown(
        text,
        document_path="demo.md",
        document_title="Title",
        max_chars=120,
        overlap_chars=20,
    )
    assert len(chunks) >= 2
    assert chunks[0].document_path == "demo.md"
    assert chunks[0].chunk_index == 0
    assert all(c.content for c in chunks)


def test_chunk_empty():
    assert chunk_markdown("   ", document_path="a.md", document_title="a") == []
