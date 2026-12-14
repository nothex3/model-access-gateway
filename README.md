# model-access-gateway

[![CI](https://github.com/nothex3/model-access-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/nothex3/model-access-gateway/actions/workflows/ci.yml)

OpenAI-совместимый шлюз на FastAPI: API-ключи, квоты RPM/RPD, маршрутизация между моделями, учёт запросов — плюс небольшой **RAG-ассистент**, который ходит в модели **только через этот шлюз**.

Portfolio project: stub provider plus optional live OpenAI-compatible backends (Groq / OpenRouter), request idempotency, Docker Compose, and an offline-friendly RAG eval suite. Built around public API concepts only.

## Architecture

```mermaid
flowchart LR
  Client[Client / SDK] -->|Bearer API key| GW[FastAPI Gateway]
  GW --> Auth[Key auth + client binding]
  Auth --> Quota[RPM / RPD check]
  Quota -->|hard reject or warn| Router[Model router]
  Router --> P1[Provider 1]
  Router -->|fallback| P2[Stub / next provider]
  P1 --> Meter[Usage counters]
  P2 --> Meter
  Meter --> DB[(SQLite / Postgres)]
  Auth --> DB
  Quota --> DB
  Client -->|GET /v1/stats| Stats[Stats endpoint]
  Stats --> DB
    Admin[Admin] -->|X-Admin-Token| Keys["/v1/admin/keys"]
  Keys --> DB
  User[User question] --> RAG[RAG service]
  RAG -->|retrieve| VDB[(pgvector / numpy store)]
  RAG -->|OpenAI client POST /v1/chat/completions| GW
  Corpus[docs/corpus markdown] -->|ingest CLI| VDB
```

## Features

| Area | What you get |
|------|----------------|
| API | `POST /v1/chat/completions` (OpenAI-style JSON + SSE `stream: true`) |
| Keys | Create / list / revoke, expiry, optional `X-Client-Id` binding |
| Quotas | Per-key RPM & RPD; `hard` (429) or `warn` (pass + `X-Quota-Warning`); consumed **before** a stream starts |
| Idempotency | `Idempotency-Key` header; conflict on body mismatch; stream replay re-emits SSE from the stored completion |
| Routing | `config/models.yaml` provider chains; stub, Groq, OpenRouter (+ failing for demos/tests) |
| Metering | Request/token totals; `GET /v1/stats` |
| RAG | Chunking + hashing embeddings (default) or optional HTTP embeddings; pgvector / numpy; `/ask` via gateway |
| Delivery | pytest, GitHub Actions, Dockerfile(s), Docker Compose (Postgres+pgvector + RAG service) |

## Quick start (local)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p data
export DATABASE_URL=sqlite:///./data/gateway.db
export ADMIN_TOKEN=dev-admin-token
uvicorn app.main:app --reload --port 8000
```

### Docker Compose (Postgres + pgvector + RAG)

```bash
docker compose up --build
# gateway: http://localhost:8000
# rag:     http://localhost:8100
```

SQLite-only gateway profile:

```bash
docker compose --profile sqlite up --build gateway-sqlite
# http://localhost:8001
```

## Curl examples

Create a key (admin):

```bash
curl -s -X POST http://localhost:8000/v1/admin/keys \
  -H "X-Admin-Token: dev-admin-token" \
  -H "Content-Type: application/json" \
  -d '{
    "client_id": "demo",
    "label": "local",
    "rpm_limit": 60,
    "rpd_limit": 10000,
    "quota_mode": "hard"
  }'
```

Chat completion:

```bash
export API_KEY=lgw_...   # from create response

curl -s http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "stub-chat",
    "messages": [{"role": "user", "content": "Hello gateway"}]
  }'
```

Streaming (`text/event-stream`, `chat.completion.chunk` events, final `[DONE]`):

```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "stub-chat",
    "stream": true,
    "messages": [{"role": "user", "content": "Hello stream"}]
  }'
```

Auth, RPM/RPD quotas, and `Idempotency-Key` checks run **before** any SSE bytes are written. Quota is consumed once at that point (even if the client disconnects mid-stream). A successful stream stores an aggregated `chat.completion` for idempotent replay; a matching retry re-emits SSE from that stored body (`Idempotent-Replayed: true`) without consuming another quota unit.

Idempotent retry:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" \
  -H "Idempotency-Key: order-42" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"pay"}]}'
```

Usage stats:

```bash
curl -s http://localhost:8000/v1/stats \
  -H "Authorization: Bearer $API_KEY"
```

Revoke a key:

```bash
curl -s -X POST http://localhost:8000/v1/admin/keys/1/revoke \
  -H "X-Admin-Token: dev-admin-token"
```

Fallback demo model (`failing` → `stub`):

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "stub-chat-with-fallback",
    "messages": [{"role": "user", "content": "try fallback"}]
  }'
```

## Live free LLM providers (Groq / OpenRouter)

The gateway ships an **OpenAI-compatible HTTP provider**. Logical models in `config/models.yaml` try the live host first and **fall back to `stub`** when the API key is missing or the upstream call fails — so local demos and CI keep working without secrets.

| Logical model | Upstream (first) | Fallback |
|---------------|------------------|----------|
| `groq-llama` | Groq `qwen/qwen3.8-27b` | `stub` |
| `openrouter-free` | OpenRouter `meta-llama/llama-3.2-3b-instruct:free` | `stub` |

### Get a free key

1. **Groq** — create an account at [console.groq.com](https://console.groq.com/keys), copy an API key, set `GROQ_API_KEY`.
2. **OpenRouter** — create a key at [openrouter.ai/keys](https://openrouter.ai/keys), set `OPENROUTER_API_KEY`. Prefer free model ids (suffix `:free`).

Never commit keys. Copy `.env.example` → `.env` and fill values locally (or use your secret store).

```bash
cp .env.example .env
# edit .env: GROQ_API_KEY=...  and/or  OPENROUTER_API_KEY=...

export GROQ_API_KEY=...          # or source .env
uvicorn app.main:app --reload --port 8000
```

Switch the chat model (gateway client or RAG):

```bash
# gateway curl
curl -s http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "groq-llama",
    "messages": [{"role": "user", "content": "Say hello in one sentence"}]
  }'

# RAG asks through the gateway — change the model name only
export GATEWAY_MODEL=groq-llama   # or openrouter-free / stub-chat
```

Without a key, `groq-llama` / `openrouter-free` still return a **stub** answer via fallback (provider field will be `stub`).

## RAG assistant (via gateway only)

Small docs Q&A over a **vendored public markdown corpus** (`docs/corpus/`: FastAPI public concepts + SimpleOne-style ITSM public concepts). Embeddings default to local deterministic **hashing** vectors (offline-friendly). Optionally set `RAG_EMBEDDING_BACKEND=openai_compatible` plus `RAG_EMBEDDING_BASE_URL` / `RAG_EMBEDDING_API_KEY` for an OpenAI-compatible `/embeddings` host (falls back to hashing if the key is empty). Chat generation always goes through the gateway’s OpenAI-compatible `POST /v1/chat/completions` (default model `stub-chat`; switch with `GATEWAY_MODEL`).

### Architecture (RAG)

1. **Ingest** — split markdown into overlapping chunks, embed, store in Postgres **pgvector** (Compose) or SQLite float blobs + numpy cosine (local/tests).
2. **Retrieve** — hybrid score (cosine + light lexical overlap), top-k chunks.
3. **Ask** — build a grounded prompt and call the gateway as an OpenAI-style client (`Authorization: Bearer …`).

### Ingest

```bash
# with gateway already running (for later /ask); ingest itself is local
export RAG_DATABASE_URL=sqlite:///./data/rag.db
python -m rag.ingest_cli --corpus docs/corpus

# or via RAG HTTP service (Compose)
curl -s -X POST http://localhost:8100/ingest
```

### Ask

```bash
# HTTP (Compose rag service bootstraps a gateway API key via ADMIN_TOKEN)
curl -s http://localhost:8100/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is an incident in ITSM?","top_k":4}'
```

Local in-process ask/eval (gateway on `:8000`):

```bash
export GATEWAY_BASE_URL=http://127.0.0.1:8000
export GATEWAY_ADMIN_TOKEN=dev-admin-token
export RAG_DATABASE_URL=sqlite:///./data/rag.db
python eval/run_eval.py --mode local
```

### Eval set

- `eval/questions.jsonl` — **25** labeled questions with expected source files and answer keywords.
- `eval/run_eval.py` — scores retrieval hit rate, answer keyword hit rate, mean keyword coverage, and latency.

**Stub eval (measured)** — `python eval/run_eval.py --mode local`, gateway `stub-chat` on `127.0.0.1:8000`, hashing embeddings, SQLite numpy store, `top_k=4`:

| Metric | Value (stub) |
|--------|----------------|
| Questions | 25 |
| Documents / chunks ingested | 10 / 20 |
| Retrieval hit rate | **1.00** |
| Answer keyword hit rate | **1.00** |
| Mean keyword coverage | **1.00** |
| Latency mean / p50 / p95 | **22.05 / 22.16 / 26.48 ms** |

These numbers are from the local **stub** provider (echoes the grounded user prompt). Keyword metrics reflect retrieval + prompt assembly on this corpus, **not** a hosted LLM.

**Live eval (measured)** — `GATEWAY_MODEL=groq-llama` (upstream Groq `qwen/qwen3.8-27b`, provider=`groq` on all 25), gateway on `127.0.0.1:8000`, hashing embeddings, SQLite numpy store, `top_k=4`, ~2.5s pacing between asks (free-tier RPM):

| Metric | Value (live Groq) |
|--------|-------------------|
| Questions | 25 |
| Documents / chunks ingested | 10 / 20 |
| Retrieval hit rate | **1.00** |
| Answer keyword hit rate | **1.00** |
| Mean keyword coverage | **0.9867** |
| Latency mean / p50 / p95 | **672.10 / 577.90 / 1060.95 ms** |

Keyword metrics still depend on retrieval + grounded prompting; latency is wall-clock ask time through the gateway to Groq (not stub).

## Configuration

| Env | Default | Meaning |
|-----|---------|---------|
| `DATABASE_URL` | `sqlite:///./data/gateway.db` | Gateway SQLAlchemy URL (SQLite or Postgres) |
| `ADMIN_TOKEN` | `dev-admin-token` | Required as `X-Admin-Token` for key admin APIs |
| `MODELS_CONFIG_PATH` | `config/models.yaml` | Logical model → provider chain |
| `DEFAULT_RPM` / `DEFAULT_RPD` | `60` / `10000` | Defaults for new keys |
| `DEFAULT_QUOTA_MODE` | `hard` | `hard` or `warn` |
| `GROQ_API_KEY` | _(empty)_ | Enables Groq for `groq-llama` (else stub fallback) |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | Override Groq OpenAI-compatible base |
| `OPENROUTER_API_KEY` | _(empty)_ | Enables OpenRouter for `openrouter-free` |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | Override OpenRouter base |
| `RAG_DATABASE_URL` | `sqlite:///./data/rag.db` | RAG store (Compose uses same Postgres + pgvector) |
| `RAG_CORPUS_DIR` | `docs/corpus` | Markdown corpus path |
| `GATEWAY_BASE_URL` | `http://127.0.0.1:8000` | OpenAI-compatible gateway base URL for RAG |
| `GATEWAY_API_KEY` | _(empty)_ | If empty, RAG creates a key via admin token |
| `GATEWAY_MODEL` | `stub-chat` | Model name sent to the gateway (`groq-llama`, …) |
| `RAG_EMBEDDING_BACKEND` | `hashing` | `hashing` or `openai_compatible` |
| `RAG_EMBEDDING_BASE_URL` / `RAG_EMBEDDING_API_KEY` | _(empty)_ | Required for HTTP embeddings; else hashing |

## Tests

```bash
pip install -r requirements.txt
pytest -v
```

**Last local run:** `42 passed` in `1.47s` (`PYTHONPATH=. pytest -q`, Python 3.12).

Coverage includes: key lifecycle and client binding, hard/warn quotas, concurrent race-safe RPM consumption, idempotency, stub routing and fallback, OpenAI-compatible provider (httpx-mocked) plus live-route stub fallback, SSE streaming (stub and mocked upstream), usage stats, RAG chunking/ingest/retrieval, hashing and optional HTTP embeddings (mocked), and ask→gateway client wiring.

## Project layout

```
app/                 # LLM gateway
rag/                 # RAG service + ingest CLI (client of the gateway)
docs/corpus/         # Vendored public sample markdown
eval/                # Labeled questions + scoring script
config/models.yaml
tests/
docker-compose.yml   # gateway + rag + pgvector Postgres
Dockerfile
Dockerfile.rag
```

## Notes

- Re-run the live RAG eval when Groq free-tier model ids change.
- OpenRouter live metrics need a run with a bound API key.

## License

MIT — see [LICENSE](LICENSE).
