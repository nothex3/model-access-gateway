# FastAPI dependency injection

Dependencies in FastAPI are reusable callables declared with `Depends`. Common uses include database sessions, authentication, shared settings, and pagination helpers.

Declare a dependency as a function (or class) and attach it to a path operation parameter: `db: Session = Depends(get_db)`. FastAPI resolves the dependency graph before calling your route, caches results within a single request when the same dependency appears more than once, and supports nested dependencies.

For authentication, a dependency can read the `Authorization` header, validate a token, and raise `HTTPException(status_code=401)` when credentials are missing or invalid. Shared rate-limit or quota checks can also live in dependencies so every protected route applies the same policy.

Yielding dependencies (`yield`) are useful for setup/teardown such as opening and closing a database session around the request lifetime.
