# FastAPI path operations

FastAPI maps HTTP methods to Python functions with decorators such as `@app.get`, `@app.post`, `@app.put`, `@app.patch`, and `@app.delete`.

A path operation has three parts: the path (for example `/items/{item_id}`), the HTTP method, and the function that handles the request. Path parameters declared in curly braces become typed function arguments. Query parameters are function arguments that are not path parameters.

Return values are automatically converted to JSON. You can declare a `response_model` on the decorator to validate and document the response shape. Status codes default to 200 for successful reads; use `status_code=` on the decorator when you need 201 for creates or other codes.

FastAPI uses Pydantic models for request bodies. Annotate a parameter with a BaseModel subclass and FastAPI reads the JSON body, validates it, and returns clear 422 errors when validation fails.
