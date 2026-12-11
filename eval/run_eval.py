#!/usr/bin/env python3
"""Score RAG quality on the labeled question set.

Modes:
  --mode local   (default) In-process ingest/retrieve + gateway chat completions
  --mode http    POST /ask against a running RAG service

Prints honest metrics from this run only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.bootstrap import ensure_gateway_api_key  # noqa: E402
from rag.config import get_rag_settings  # noqa: E402
from rag.embeddings import create_embedder  # noqa: E402
from rag.gateway_client import GatewayClient  # noqa: E402
from rag.service import RagService  # noqa: E402
from rag.store import VectorStore  # noqa: E402


def load_questions(path: Path) -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        items.append(json.loads(line))
    return items


def keyword_stats(text: str, keywords: list[str]) -> tuple[bool, float, int]:
    lower = text.lower()
    if not keywords:
        return False, 0.0, 0
    hits = sum(1 for kw in keywords if kw.lower() in lower)
    return hits > 0, hits / len(keywords), hits


def source_hit(source_paths: list[str], expected: list[str]) -> bool:
    path_set = set(source_paths)
    return any(exp in path_set for exp in expected)


def main(argv: list[str] | None = None) -> int:
    settings = get_rag_settings()
    parser = argparse.ArgumentParser(description="Run RAG eval")
    parser.add_argument("--questions", default=str(ROOT / "eval" / "questions.jsonl"))
    parser.add_argument("--corpus", default=settings.rag_corpus_dir)
    parser.add_argument("--database-url", default=settings.rag_database_url)
    parser.add_argument("--mode", choices=["local", "http"], default="local")
    parser.add_argument("--rag-url", default=f"http://127.0.0.1:{settings.rag_port}")
    parser.add_argument("--top-k", type=int, default=settings.rag_top_k)
    parser.add_argument(
        "--skip-gateway",
        action="store_true",
        help="Score retrieval only (answer text = joined retrieved chunks)",
    )
    parser.add_argument("--json-out", default="")
    args = parser.parse_args(argv)

    questions = load_questions(Path(args.questions))
    if not questions:
        print("No questions loaded", file=sys.stderr)
        return 2

    retrieval_hits = 0
    answer_hits = 0
    keyword_coverage_sum = 0.0
    latencies_ms: list[float] = []
    details: list[dict] = []

    service: RagService | None = None
    ingest_stats: dict
    if args.mode == "local":
        store = VectorStore(args.database_url, embedding_dim=settings.rag_embedding_dim)
        embedder = create_embedder(
            backend=settings.rag_embedding_backend,
            dim=settings.rag_embedding_dim,
            base_url=settings.rag_embedding_base_url,
            api_key=settings.rag_embedding_api_key,
            model=settings.rag_embedding_model,
        )
        api_key = "unused"
        if not args.skip_gateway:
            api_key = ensure_gateway_api_key(
                base_url=settings.gateway_base_url,
                admin_token=settings.gateway_admin_token,
                existing_key=settings.gateway_api_key,
            )
        gateway = GatewayClient(base_url=settings.gateway_base_url, api_key=api_key)
        service = RagService(
            store,
            embedder,
            gateway,
            top_k=args.top_k,
            model=settings.gateway_model,
            chunk_max_chars=settings.rag_chunk_max_chars,
            chunk_overlap=settings.rag_chunk_overlap,
        )
        ingest_stats = service.ingest_corpus(args.corpus, clear=True)
    else:
        ingest_stats = {"mode": "http", "rag_url": args.rag_url}

    for q in questions:
        t0 = time.perf_counter()
        if args.mode == "local":
            assert service is not None
            if args.skip_gateway:
                retrieved = service.retrieve(q["question"], top_k=args.top_k)
                answer = "\n".join(c.content for c in retrieved)
                source_paths = [c.document_path for c in retrieved]
                model = "retrieval-only"
                provider = None
            else:
                result = service.ask(q["question"], top_k=args.top_k)
                answer = result.answer
                source_paths = [s["document_path"] for s in result.sources]
                model = result.model
                provider = result.provider
        else:
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(
                    args.rag_url.rstrip("/") + "/ask",
                    json={"question": q["question"], "top_k": args.top_k},
                )
                resp.raise_for_status()
                payload = resp.json()
            answer = payload.get("answer") or ""
            source_paths = [s.get("document_path") for s in (payload.get("sources") or [])]
            model = payload.get("model")
            provider = payload.get("provider")

        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies_ms.append(elapsed_ms)

        r_hit = source_hit(source_paths, q.get("expected_sources") or [])
        a_hit, coverage, _ = keyword_stats(
            answer, q.get("expected_answer_keywords") or []
        )

        retrieval_hits += int(r_hit)
        answer_hits += int(a_hit)
        keyword_coverage_sum += coverage
        details.append(
            {
                "id": q["id"],
                "retrieval_hit": r_hit,
                "answer_hit": a_hit,
                "keyword_coverage": round(coverage, 3),
                "latency_ms": round(elapsed_ms, 2),
                "model": model,
                "provider": provider,
                "sources": source_paths,
            }
        )

    n = len(questions)
    latencies_ms.sort()
    p50 = latencies_ms[n // 2]
    p95 = latencies_ms[min(n - 1, int(n * 0.95))]
    summary = {
        "questions": n,
        "retrieval_hit_rate": round(retrieval_hits / n, 4),
        "answer_keyword_hit_rate": round(answer_hits / n, 4),
        "mean_keyword_coverage": round(keyword_coverage_sum / n, 4),
        "latency_ms": {
            "mean": round(sum(latencies_ms) / n, 2),
            "p50": round(p50, 2),
            "p95": round(p95, 2),
        },
        "mode": args.mode,
        "skip_gateway": args.skip_gateway,
        "top_k": args.top_k,
        "ingest": ingest_stats,
        "gateway_base_url": None if args.skip_gateway else settings.gateway_base_url,
        "gateway_model": None if args.skip_gateway else settings.gateway_model,
    }

    report = {"summary": summary, "details": details}
    print(json.dumps(report, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
