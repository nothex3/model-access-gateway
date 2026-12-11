# model-access-gateway

OpenAI-совместимый шлюз на FastAPI: API-ключи, квоты RPM/RPD, маршрутизация между моделями, учёт запросов.

Open-source portfolio MVP: stub provider with fallback, idempotency, Docker Compose. Public concepts only — no proprietary internals.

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
| Delivery | pytest, Dockerfile, Docker Compose (Postgres default + SQLite profile) |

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

### Docker Compose (Postgres)

```bash
docker compose up --build
# gateway: http://localhost:8000
```

SQLite-only profile:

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

## Configuration

| Env | Default | Meaning |
|-----|---------|---------|
| `DATABASE_URL` | `sqlite:///./data/gateway.db` | SQLAlchemy URL (SQLite or Postgres) |
| `ADMIN_TOKEN` | `dev-admin-token` | Required as `X-Admin-Token` for key admin APIs |
| `MODELS_CONFIG_PATH` | `config/models.yaml` | Logical model → provider chain |
| `DEFAULT_RPM` / `DEFAULT_RPD` | `60` / `10000` | Defaults for new keys |
| `DEFAULT_QUOTA_MODE` | `hard` | `hard` or `warn` |

## Tests

```bash
pip install -r requirements.txt
pytest -v
```

**Last run (this workspace):** `19 passed` in `0.74s` (`pytest -q`, Python 3.12.3).

Covered: key lifecycle & client binding, hard/warn quotas, concurrent race-safe RPM consumption (40 workers / limit 10 and HTTP 25/5), idempotency replay & conflict, stub routing + fallback, usage stats.

## Project layout

```
app/
  main.py           # FastAPI app
  keys.py           # create / revoke / resolve
  quotas.py         # RPM/RPD, race-safe consume
  routing.py        # model → provider chain
  metering.py       # counters + stats
  providers/        # stub + failing (+ register hook)
  routers/          # HTTP routes
config/models.yaml
tests/
docker-compose.yml
Dockerfile
```

## Follow-ups (not in this MVP)

- RAG client that talks to models **through this gateway** (chunking, pgvector, eval set)
- Separate ITSM knowledge-base RAG and marketplace review-draft repos

## License

MIT — see [LICENSE](LICENSE).
