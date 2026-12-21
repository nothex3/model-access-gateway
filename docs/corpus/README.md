# Vendored markdown corpus

Markdown corpus indexed by the RAG service and used by `eval/run_eval.py`.

## Sources / provenance

| Files | What they are | What they are not |
|-------|----------------|-------------------|
| `fastapi-*.md` | Original short summaries of **publicly documented** FastAPI concepts (path operations, dependencies, middleware/CORS, testing, OAuth2 helpers) | Not copied verbatim from the FastAPI documentation site or other copyrighted FastAPI material |
| `simpleone-*.md` | Original short summaries of **well-known public ITSM concepts** (incidents, changes, CMDB/CI, catalog, SLA/assignment), written in a SimpleOne-style help tone | Not proprietary SimpleOne product source, internal KB exports, or licensed help text |

These files are self-contained so ingest and eval work without network access. Re-ingest after edits:

```bash
python -m rag.ingest_cli --corpus docs/corpus
```
