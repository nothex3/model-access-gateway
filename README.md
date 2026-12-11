# model-access-gateway

OpenAI-совместимый шлюз на FastAPI: API-ключи, квоты RPM/RPD, маршрутизация между моделями, учёт запросов — плюс небольшой **RAG-ассистент**, который ходит в модели **только через этот шлюз**.

Open-source portfolio MVP: stub provider with fallback, idempotency, Docker Compose, offline-friendly RAG eval. Public concepts only — no proprietary internals.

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
  Admin[Admin] -->|X-Admin-Token| Keys[/v1/admin/keys]
  Keys --> DB
  User[User question] --> RAG[RAG service]
  RAG -->|retrieve| VDB[(pgvector / numpy store)]
  RAG -->|OpenAI client POST /v1/chat/completions| GW
  Corpus[docs/corpus markdown] -->|ingest CLI| VDB
```

## Features

| Area | What you get |
|------|----------------|
| API | `POST /v1/chat/completions` (OpenAI-style JSON) |
| Keys | Create / list / revoke, expiry, optional `X-Client-Id` binding |
| Quotas | Per-key RPM & RPD; `hard` (429) or `warn` (pass + `X-Quota-Warning`) |
| Idempotency | `Idempotency-Key` header; conflict on body mismatch |
| Routing | `config/models.yaml` provider chains; stub + failing providers for demos/tests |
| Metering | Request/token totals; `GET /v1/stats` |
| RAG | Chunking + hashing embeddings + pgvector (Compose) / numpy-cosine (SQLite); `/ask` via gateway |
| Delivery | pytest, Dockerfile(s), Docker Compose (Postgres+pgvector + RAG service) |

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

## RAG assistant (via gateway only)

Small docs Q&A over a **vendored public markdown corpus** (`docs/corpus/`: FastAPI public concepts + SimpleOne-style ITSM public concepts). Embeddings are local deterministic hashing vectors (offline-friendly). Chat generation always goes through the gateway’s OpenAI-compatible `POST /v1/chat/completions` (default model `stub-chat`).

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

**Measured this turn** (`python eval/run_eval.py --mode local`, gateway `stub-chat` on `127.0.0.1:8000`, SQLite numpy store, `top_k=4`):

| Metric | Value |
|--------|-------|
| Questions | 25 |
| Documents / chunks ingested | 10 / 20 |
| Retrieval hit rate | **1.00** |
| Answer keyword hit rate | **1.00** |
| Mean keyword coverage | **1.00** |
| Latency mean / p50 / p95 | **22.05 / 22.16 / 26.48 ms** |

Note: generation used the local **stub** provider through the gateway (echoes the grounded user prompt). Keyword metrics therefore reflect retrieval + prompt assembly quality on this corpus, not a hosted LLM.

## Configuration

| Env | Default | Meaning |
|-----|---------|---------|
| `DATABASE_URL` | `sqlite:///./data/gateway.db` | Gateway SQLAlchemy URL (SQLite or Postgres) |
| `ADMIN_TOKEN` | `dev-admin-token` | Required as `X-Admin-Token` for key admin APIs |
| `MODELS_CONFIG_PATH` | `config/models.yaml` | Logical model → provider chain |
| `DEFAULT_RPM` / `DEFAULT_RPD` | `60` / `10000` | Defaults for new keys |
| `DEFAULT_QUOTA_MODE` | `hard` | `hard` or `warn` |
| `RAG_DATABASE_URL` | `sqlite:///./data/rag.db` | RAG store (Compose uses same Postgres + pgvector) |
| `RAG_CORPUS_DIR` | `docs/corpus` | Markdown corpus path |
| `GATEWAY_BASE_URL` | `http://127.0.0.1:8000` | OpenAI-compatible gateway base URL for RAG |
| `GATEWAY_API_KEY` | _(empty)_ | If empty, RAG creates a key via admin token |
| `GATEWAY_MODEL` | `stub-chat` | Model name sent to the gateway |

## Tests

```bash
pip install -r requirements.txt
pytest -v
```

**Last run (this workspace):** `28 passed` in `1.02s` (`pytest -q`, Python 3.12.3).

Covered: key lifecycle & client binding, hard/warn quotas, concurrent race-safe RPM consumption, idempotency, stub routing + fallback, usage stats, RAG chunking/ingest/retrieval, ask→gateway client wiring.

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

## Follow-ups (separate repos)

- ITSM knowledge-base RAG assistant repo
- Marketplace review-draft service repo

## License

MIT — see [LICENSE](LICENSE).
