# FastAPI middleware and CORS

Middleware wraps every request and response. FastAPI (via Starlette) lets you add middleware with `app.add_middleware`. Typical uses are request timing, logging, security headers, and CORS.

CORS (Cross-Origin Resource Sharing) controls which browser origins may call your API. Enable it with `CORSMiddleware` and configure `allow_origins`, `allow_methods`, `allow_headers`, and optionally `allow_credentials`. For local development you might allow `http://localhost:3000`; in production list only trusted front-end origins.

Middleware order matters: the last middleware added is the outermost wrapper. Exceptions raised in routes can be turned into JSON error responses by exception handlers registered on the application.
