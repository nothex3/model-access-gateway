# model-access-gateway

[![CI](https://github.com/nothex3/model-access-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/nothex3/model-access-gateway/actions/workflows/ci.yml)

OpenAI-совместимый LLM-шлюз на FastAPI: API-ключи, квоты RPM/RPD, маршрутизация между моделями и учёт запросов. В репозитории также RAG-сервис, который обращается к моделям **только через этот шлюз**.

Сервис выдаёт ключи, проверяет лимиты, маршрутизирует `POST /v1/chat/completions` (JSON и SSE) на цепочку провайдеров из `config/models.yaml` и пишет usage. Провайдеры: локальный `stub`, OpenAI-совместимые Groq и OpenRouter. Хранилище — SQLite или Postgres. RAG индексирует markdown-корпус, ищет релевантные чанки и вызывает chat completions через шлюз.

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

Запрос к шлюзу проходит так: аутентификация ключа → проверка RPM/RPD → маршрутизация по цепочке провайдеров → запись usage. RAG читает корпус, достаёт top-k чанков и вызывает шлюз как OpenAI-клиент.

## Features

| Area | What the service provides |
|------|---------------------------|
| API | `POST /v1/chat/completions` (OpenAI-style JSON + SSE `stream: true`) |
| Keys | Create / list / get / revoke, expiry, optional `X-Client-Id` binding |
| Quotas | Per-key RPM & RPD; `hard` (429) or `warn` (pass + `X-Quota-Warning`); consumed **before** a stream starts |
| Idempotency | `Idempotency-Key` header; conflict on body mismatch; stream replay re-emits SSE from the stored completion |
| Routing | `config/models.yaml` provider chains; `stub`, Groq, OpenRouter; `failing` provider for fallback checks |
| Metering | Request/token totals; `GET /v1/stats` |
| RAG | Chunking + hashing embeddings (default) or optional HTTP embeddings; pgvector / numpy; `/ask` via the gateway |
| Delivery | pytest, GitHub Actions, Dockerfile(s), Docker Compose (Postgres+pgvector + RAG service) |

## API

Интерактивная схема: `/docs` у шлюза (`:8000`) и у RAG (`:8100`).

### Gateway

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| `GET` | `/health` | — | Liveness and version |
| `GET` | `/` | — | Service index (`docs`, `health`, `chat`) |
| `POST` | `/v1/chat/completions` | `Authorization: Bearer <key>` or `X-API-Key` | Chat completion; optional `stream: true` (`text/event-stream`) |
| `GET` | `/v1/stats` | Same as chat | Request and token totals for the key |
| `POST` | `/v1/admin/keys` | `X-Admin-Token` | Create a key |
| `GET` | `/v1/admin/keys` | `X-Admin-Token` | List keys |
| `GET` | `/v1/admin/keys/{id}` | `X-Admin-Token` | Key metadata |
| `POST` | `/v1/admin/keys/{id}/revoke` | `X-Admin-Token` | Revoke a key |

Chat and stats also accept optional `X-Client-Id` when the key is bound to a client.

Headers on chat:

- `Idempotency-Key` — replay a stored completion for the same body; mismatch returns a conflict.
- `X-Quota-Warning` — set in `warn` quota mode when the limit is exceeded.

### RAG service

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness, version, store stats, gateway URL |
| `GET` | `/` | Service index (`docs`, `health`, `ask`, `ingest`) |
| `POST` | `/ingest` | Re-index `RAG_CORPUS_DIR` (`clear` query, default `true`) |
| `POST` | `/ask` | Retrieve top-k chunks and complete the answer through the gateway |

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

Скопируйте `.env.example` → `.env`, если удобнее держать переменные в файле. Ключи провайдеров в git не коммитить.

## Deploy

Образы: `Dockerfile` (шлюз, порт 8000) и `Dockerfile.rag` (RAG, порт 8100). Полный стек — Docker Compose.

### Docker Compose (Postgres + pgvector + RAG)

```bash
docker compose up --build
# gateway: http://localhost:8000
# rag:     http://localhost:8100
```

Compose поднимает Postgres 16 с pgvector, шлюз на `8000` и RAG на `8100`. Переменные `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `ADMIN_TOKEN`, `GATEWAY_MODEL` и backend эмбеддингов берутся из окружения (см. `docker-compose.yml`).

SQLite-only gateway profile:

```bash
docker compose --profile sqlite up --build gateway-sqlite
# http://localhost:8001
```

CI (`.github/workflows/ci.yml`) на push и pull request в `main` ставит зависимости на Python 3.12 и запускает `pytest -q`.

## Curl examples

Create a key (admin):

```bash
curl -s -X POST http://localhost:8000/v1/admin/keys \
  -H "X-Admin-Token: dev-admin-token" \
  -H "Content-Type: application/json" \
  -d '{
    "client_id": "app-backend",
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

Fallback route (`failing` → `stub`):

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "stub-chat-with-fallback",
    "messages": [{"role": "user", "content": "try fallback"}]
  }'
```

## Live LLM providers (Groq / OpenRouter)

Шлюз содержит **OpenAI-compatible HTTP provider**. Логические модели в `config/models.yaml` сначала вызывают внешний хост и **переключаются на `stub`**, если API-ключ не задан или upstream вернул ошибку. Так локальный запуск и CI работают без секретов.

| Logical model | Upstream (first) | Fallback |
|---------------|------------------|----------|
| `groq-llama` | Groq `qwen/qwen3.8-27b` | `stub` |
| `openrouter-free` | OpenRouter `meta-llama/llama-3.2-3b-instruct:free` | `stub` |

### Provider keys

1. **Groq** — ключ в [console.groq.com](https://console.groq.com/keys), переменная `GROQ_API_KEY`.
2. **OpenRouter** — ключ в [openrouter.ai/keys](https://openrouter.ai/keys), переменная `OPENROUTER_API_KEY`. Для маршрута `openrouter-free` в конфиге указан id с суффиксом `:free`.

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

## RAG service (via gateway only)

Q&A по **вендорному публичному markdown-корпусу** (`docs/corpus/`: публичные концепции FastAPI и ITSM в стиле SimpleOne). Эмбеддинги по умолчанию — локальные детерминированные **hashing**-векторы. Опционально: `RAG_EMBEDDING_BACKEND=openai_compatible` плюс `RAG_EMBEDDING_BASE_URL` / `RAG_EMBEDDING_API_KEY` для OpenAI-совместимого `/embeddings` (при пустом ключе — hashing). Генерация всегда идёт через `POST /v1/chat/completions` шлюза (модель по умолчанию `stub-chat`; смена — `GATEWAY_MODEL`).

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

**Last local run:** `42 passed` in `1.34s` (`PYTHONPATH=. pytest -q`, Python 3.12).

Coverage includes: key lifecycle and client binding, hard/warn quotas, concurrent race-safe RPM consumption, idempotency, stub routing and fallback, OpenAI-compatible provider (httpx-mocked) plus live-route stub fallback, SSE streaming (stub and mocked upstream), usage stats, RAG chunking/ingest/retrieval, hashing and optional HTTP embeddings (mocked), and ask→gateway client wiring.

## Project layout

```
app/                 # LLM gateway
rag/                 # RAG service + ingest CLI (client of the gateway)
docs/corpus/         # Vendored public markdown corpus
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
