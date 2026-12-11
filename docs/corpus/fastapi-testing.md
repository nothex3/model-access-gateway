# FastAPI testing

FastAPI applications are tested with `TestClient` from `fastapi.testclient` (Starlette's test client backed by HTTPX). Create a client with `TestClient(app)` and call `client.get`, `client.post`, and other methods without starting a real server.

Override dependencies in tests with `app.dependency_overrides[get_db] = override_get_db` so routes use an in-memory database or fakes. Clear overrides after each test to avoid leakage between cases.

Assert on `response.status_code` and `response.json()`. For OpenAPI contract checks, inspect `app.openapi()` or hit `/openapi.json`. Asynchronous route handlers are supported by the sync TestClient; for fully async tests you can use `httpx.AsyncClient` with ASGI transport.
