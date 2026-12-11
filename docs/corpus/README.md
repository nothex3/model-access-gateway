# Sample corpus (vendored)

Tiny offline-friendly markdown corpus used by the RAG assistant demos and evals.

## Sources / provenance

| Files | What they are | What they are not |
|-------|----------------|-------------------|
| `fastapi-*.md` | Original short summaries of **publicly documented** FastAPI concepts (path operations, dependencies, middleware/CORS, testing, OAuth2 helpers), written for this repo | Not copied from the FastAPI docs site or any copyrighted tutorial verbatim |
| `simpleone-*.md` | Original short summaries of **well-known public ITSM concepts** (incidents, changes, CMDB/CI, catalog, SLA/assignment), phrased in a SimpleOne-*style* help tone for portfolio demos | Not proprietary SimpleOne product source, internal KB exports, or licensed help text |

These files are intentionally small and self-contained so ingest and eval work without network access. Re-ingest after edits:

```bash
python -m rag.ingest_cli --corpus docs/corpus
```
