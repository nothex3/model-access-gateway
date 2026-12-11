# FastAPI security and OAuth2

FastAPI includes helpers under `fastapi.security` for common auth patterns. `OAuth2PasswordBearer` expects an `Authorization: Bearer <token>` header and integrates with OpenAPI so interactive docs show a login flow.

A typical pattern: define `oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")`, depend on it in a `get_current_user` function, decode the JWT or opaque token, load the user, and raise 401 when invalid. Password flows often use `OAuth2PasswordRequestForm` on a `/token` endpoint that verifies username and password and returns an access token.

API-key auth can use `APIKeyHeader` or `APIKeyQuery`. Never log raw secrets. Prefer short-lived tokens and rotate signing keys. Scope claims (if you use OAuth2 scopes) can gate admin-only routes.
