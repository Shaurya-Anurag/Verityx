# Verityx API

FastAPI service for evidence retrieval, AI-assisted freshness assessment, history and monitors.

## Setup
```bash
cd backend
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --reload --port 8030
```
Edit .env and add TAVILY_API_KEY. For semantic assessment configure BIFROST_BASE_URL, BIFROST_API_KEY (if required), and BIFROST_MODEL. API docs at /docs.

Without Bifrost, Verityx retrieves and stores evidence but deliberately returns insufficient_evidence rather than inventing a verdict. Monitors are persisted watch definitions; automatic scheduled rechecks are not yet implemented.


## Assessment audit records

Each completed analysis stores an `audit` object alongside the original
claim, evidence and result. It includes a request ID, retrieval provider/query,
retrieval timestamp and latency, evidence snapshot SHA-256, assessment provider
and model (when configured), prompt version, model timeout/token configuration,
prepared evidence, model latency, raw model response and its SHA-256, finish
reason, and explicit provider failure classification. API keys are never stored.

A configured model call that times out or returns invalid output is recorded
with `execution_status="provider_error"` and `method="provider_error"`.
Its display status remains `insufficient_evidence` as a safe user-facing
fallback, but it must not be scored as a semantic abstention. Retrieve the
complete audit record through `GET /api/analyses/{id}`.

SQLite startup performs additive migrations for `audit_json` and
`execution_status`; existing analysis rows are retained and receive empty
audit metadata plus a legacy completed execution status. This migration does
not retroactively reconstruct historical traces.
