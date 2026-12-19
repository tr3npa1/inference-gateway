# Inference Gateway

Serve ONNX and PyTorch models behind one FastAPI endpoint. A request selects one model version, runs its valid rows and returns the actual producer with each result. PostgreSQL manages deployments. Redis shares quotas and optional cached predictions across workers.

## Local demo

From the checkout with Python 3.12 and uv, run the following in PowerShell. Anonymous access includes administrative routes. Use it only for this isolated loopback demo.

```powershell
uv sync --locked --all-extras
uv run --locked --all-extras python -m load_tests.prepare_tensor_fixture
$env:GATEWAY_MODEL_MANIFEST = (Resolve-Path artifacts/affine/models.json).Path
$env:GATEWAY_ALLOW_ANONYMOUS = 'true'
uv run --locked --all-extras uvicorn api.main:create_app --factory --host 127.0.0.1
```

In a second terminal, send one row. Both `affine` (ONNX) and `affine-torch` (PyTorch) return `[5,-1]` for this input.

```powershell
$base = 'http://127.0.0.1:8000/v1/models/affine'
Invoke-RestMethod "$base/predict" -Method Post -ContentType application/json -Body '{"input":[1,2,3,4]}'
```

Use `POST /v1/models/{model}/predict-batch` with `{"inputs":[[1,2,3,4],[1]]}` for ordered results. The second item gets an individual shape error. Limits are 64 rows and 4,194,304 elements per input or output batch. Pass `"version":"1"` to pin either endpoint. A pin bypasses canary routing and fallback.

`GET /health/live` checks the process. `GET /health/ready` returns 503 outside the serving lifetime. The interactive API is at `/docs` unless `GATEWAY_DOCS_ENABLED=false`.

## Access

Model routes are closed by default. Set environment variables in the server process, as shown in `.env.example`. For protected operation, disable anonymous access, set `GATEWAY_REDIS_URL` and point `GATEWAY_ACCESS_FILE` at a private JSON file. Replace each placeholder with a distinct lowercase SHA-256 hex digest of a high-entropy token.

```json
{
  "admin_sha256": "<admin digest>",
  "tenants": [{
    "name": "alpha", "key_sha256": "<tenant digest>", "models": ["affine"],
    "requests_per_minute": 60, "rows_per_day": 10000
  }]
}
```

Send the original token in `Authorization: Bearer <token>` over TLS. The admin manages the registry. Tenants predict only on allowed models. Redis charges one request and all submitted rows before lookup, including cache hits. Retries consume no extra quota. Use distinct limit and cache namespaces for separate environments.

## Register and deploy

Set `GATEWAY_DATABASE_URL` to a `postgresql+psycopg://user:password@host/database` URL and `GATEWAY_ARTIFACT_ROOT` to a trusted, immutable model directory. Run `uv run --locked --all-extras alembic upgrade head` before startup. Migrations in `registry/migrations/` are the schema history. A registered name takes precedence over the local manifest.

1. Send `POST /v1/models` with `{"name":"affine"}`. Read or list models with `GET /v1/models`.
2. Send one entry from `models.json` to `POST /v1/models/affine/versions`, adding `sha256` for its file. Use paths relative to the artifact root. Assign distinct versions such as `"1"` for ONNX and `"2"` for PyTorch. Only load artifacts from trusted publishers.
3. Read `GET /v1/models/affine/deployment`, then `PUT` the complete policy to that URL with its current revision. For example, once versions 1, 2 and 3 exist, use the following policy.

```json
{"active_version":"1","canary":{"version":"2","percent":25},"fallback_version":"3","expected_revision":0}
```

Version 2 gets about 25% of unpinned requests. The default window keeps 100 candidate outcomes. After 20 samples, two or more failures exceeding 10% of samples stop the split. Set `max_p95_ms` for a latency guard. Read `GET …/deployment/health` for the window and last rollback. Send `POST …/deployment/rollback` with `{"expected_revision":1}` using the latest revision to stop a canary or restore a previous stable version. A stale write returns 409.

Export new PyTorch models in evaluation mode with `torch.export` and save them as `.pt2`. Give the batch dimension the full configured range. Existing TorchScript files use the legacy loader and may emit a deprecation warning. Register an export as a new version to preserve the original digest.

## Execution and failures

| Where | Behaviour |
| --- | --- |
| `api/` | Authenticates, enforces quotas and chooses a version once. Disallowed keys return 401/403, exhausted quota 429 and unavailable quota storage 503. |
| `serving/` | Each loaded version runs one calculation at a time per worker. Set `GATEWAY_BATCH_WINDOW_MS` above zero to group rows. `GATEWAY_QUEUE_BATCHES` sets waiting capacity in batches or enables a queue with a zero window. A full queue returns 503. |
| `serving/cache.py` | Set `cache_ttl_seconds` above zero only for deterministic, independent rows. Cache entries are tenant and model specific. Redis read failures bypass caching. |
| `reliability/` | Three consecutive failures open a version's circuit for 30 seconds by default. One probe can reopen traffic. Execution failure, execution timeout or an open circuit allows one compatible spare within `GATEWAY_TIMEOUT_SECONDS` (default 30). |
| `registry/` | Records candidate outcomes before fallback. A rescued request can still trigger rollback. Health reporting failures leave the prediction intact. |

A failed execution returns 502, an open circuit 503 and an expired deadline 504 when no recovery succeeds. Match errors to responses using `X-Request-ID`.

## Checks and CPU baseline

Run `uv run --locked --all-extras ruff check .`, `uv run --locked --all-extras ruff format --check .` and `uv run --locked --all-extras pytest -q -rs`. Set `GATEWAY_TEST_DATABASE_URL` to a migrated disposable database and `GATEWAY_TEST_REDIS_URL` to an isolated Redis instance to include integration cases.

The original Windows CPU run used five warmups and 100 sequential requests per path. Times are milliseconds for a four-value input. These are historical measurements.

| Backend | Direct p50 | HTTP p50 | HTTP p95 | HTTP p99 |
| --- | ---: | ---: | ---: | ---: |
| ONNX Runtime | 0.19 | 6.35 | 7.30 | 7.64 |
| TorchScript | 0.21 | 6.59 | 7.23 | 7.90 |

To repeat locally, register CPU versions 1 and 2 as above in an anonymous loopback instance with the fixture directory as its artifact root. Run `uv run --locked --all-extras python -m load_tests.baseline --model affine`. Raw samples go to `load_tests/raw/`.
