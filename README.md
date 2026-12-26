# Inference Gateway

Serve ONNX and PyTorch predictions and optional local chat through FastAPI. A tensor request selects one version, runs its valid rows and reports the actual producer. PostgreSQL manages tensor deployments. Redis shares quotas and optional cached tensor predictions across workers.

## Request path

The gateway authenticates the caller, charges quota and resolves a version before checking the cache. This keeps tenant results and model versions separate. Hits return immediately. Misses enter the selected model’s bounded queue. A failed attempt can use one compatible fallback within the original deadline. The response identifies the actual producer. The gateway records timings, trace IDs and candidate outcomes even when the fallback succeeds.

## Start the stack

With Docker Compose 2.23.1 or newer, run `docker compose up --build --wait`. The CPU image builds three small models. After PostgreSQL and Redis are healthy, the gateway migrates the database and warms the models. Use the prediction below at port 8000. Open [Prometheus](http://127.0.0.1:9090/targets) or [Grafana](http://127.0.0.1:3000/d/inference-gateway) (initial login `admin` / `admin`). Allow two 15-second scrapes for rates. Prometheus shares the gateway's network so the same loopback target works on the host.

This local stack publishes only on loopback and enables anonymous access, including administration. Use it on a trusted machine. Keep real credentials and artifacts outside the build context. `docker compose down` stops the stack and retains the database and downloaded models.

For optional chat, start Ollama and download the model before enabling it on the gateway.

```powershell
docker compose --profile chat up -d ollama
docker compose --profile chat exec ollama ollama pull smollm2:135m-instruct-q4_0
$env:GATEWAY_LLM_MODEL = 'smollm2:135m-instruct-q4_0'
docker compose --profile chat up --build --wait
```

Use the chat request below. Stop with `docker compose --profile chat down` and clear the model variable before returning to tensor-only mode.

GitHub Actions builds the stack on pushes and pull requests, validates the Prometheus configuration and runs `docker compose run --rm --no-deps checks`. The checks require a running disposable stack. They exercise a real HTTP prediction, lint, formatting and the suite with PostgreSQL and Redis. Skips fail the job.

## Local demo without Docker

From the checkout with Python 3.12 and uv, run the following in PowerShell. Anonymous access includes administrative routes. Use it only for this isolated loopback demo.

```powershell
uv sync --locked --all-extras
uv run --locked --all-extras python -m load_tests.prepare_tensor_fixture
$env:GATEWAY_MODEL_MANIFEST = (Resolve-Path artifacts/affine/models.json).Path
$env:GATEWAY_ALLOW_ANONYMOUS = 'true'
uv run --locked --all-extras uvicorn api.main:create_app --factory --host 127.0.0.1 --no-access-log
```

In a second terminal, send one row. Both `affine` (ONNX) and `affine-torch` (PyTorch) return `[5,-1]` for this input.

```powershell
$base = 'http://127.0.0.1:8000/v1/models/affine'
Invoke-RestMethod "$base/predict" -Method Post -ContentType application/json -Body '{"input":[1,2,3,4]}'
```

Use `classifier` in place of `affine` to return `[0]`, the index of the larger score. The two-class ONNX fixture compares `x0 + 2*x1` with `x2 - x3`. Ties go to class 0. It measures serving overhead, with no claim about model accuracy.

Use `POST /v1/models/{model}/predict-batch` with `{"inputs":[[1,2,3,4],[1]]}` for ordered results. The second item gets an individual shape error. Limits are 64 rows and 4,194,304 elements per input or output batch. Pass `"version":"1"` to pin either endpoint. A pin bypasses canary routing and fallback.

`GET /health/live` checks the process. `GET /health/ready` returns 503 outside the serving lifetime. The interactive API is at `/docs` unless `GATEWAY_DOCS_ENABLED=false`.

## Local chat

With Ollama running, use these settings before starting the demo gateway. Chat is disabled until you set `GATEWAY_LLM_MODEL`. A chat-only worker can omit the tensor manifest.

```powershell
ollama pull smollm2:135m-instruct-q4_0
$env:GATEWAY_LLM_MODEL = 'smollm2:135m-instruct-q4_0'
$env:GATEWAY_ALLOW_ANONYMOUS = 'true'
uv run --locked uvicorn api.main:create_app --factory --host 127.0.0.1 --no-access-log
```

Send a conversation from a second terminal.

```powershell
$body = '{"messages":[{"role":"user","content":"Describe a sunny morning."}],"max_tokens":48}'
Invoke-RestMethod 'http://127.0.0.1:8000/v1/models/local-chat/chat' -Method Post -ContentType application/json -Body $body
```

The response includes `request_id`, the public `model`, `backend` (`local-llm`), `content` and `finish_reason` (`stop` or `length`). Send any needed history on each call. Supply 1–32 text messages with roles `system`, `user` or `assistant`, each up to 4,096 characters. The output limit is 1–1,024 tokens, default 128. The server's context window still applies.

- `GATEWAY_LLM_NAME` sets the public name, default `local-chat`. Give it a distinct name in tenant allowlists. One conversation consumes one request and one daily row. Chat bypasses tensor batching, cache, registry splits and fallback.
- `GATEWAY_LLM_BASE_URL` defaults to `http://127.0.0.1:11434/v1`. For vLLM, set it to the trusted server's `/v1` base and use a served model with a chat template. The gateway posts to `chat/completions` with streaming disabled. It passes no tenant credentials or cookies. Readiness tracks the gateway lifecycle. The first chat contacts the model server.
- One chat runs per worker. Another gets 503 while busy. A failed call or invalid reply returns 502. The model budget (`GATEWAY_LLM_TIMEOUT_SECONDS`, default 25) and the overall request deadline both return 504 if exceeded. Three consecutive backend failures or model timeouts open the circuit for 30 seconds. A caller leaving releases the gateway slot.
- Request metrics include `operation="chat"`. Execution metrics include `backend="local-llm"`. Both latency histograms include chat, which can raise the combined p95. Chat adds no tensor batch samples.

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

Each version has one FIFO queue per worker. Only adjacent rows from the same authenticated tenant can share a model call. A tenant change dispatches a partial batch immediately. The queue capacity and circuit breaker are still shared. Enable dynamic batching and row caching only for models that process rows independently.

## Register and deploy

Set `GATEWAY_DATABASE_URL` to a `postgresql+psycopg://user:password@host/database` URL and `GATEWAY_ARTIFACT_ROOT` to a trusted, immutable model directory. Run `uv run --locked --all-extras alembic upgrade head` before startup. Migrations in `registry/migrations/` are the schema history. A registered name takes precedence over the local manifest.

1. Send `POST /v1/models` with `{"name":"affine"}`. Read or list models with `GET /v1/models`.
2. Send one entry from `models.json` to `POST /v1/models/affine/versions`, adding `sha256` for its file. Use paths relative to the artifact root. Assign distinct versions such as `"1"` for ONNX and `"2"` for PyTorch. Only load artifacts from trusted publishers.
3. Read `GET /v1/models/affine/deployment`, then `PUT` the complete policy to that URL with its current revision. For example, once versions 1, 2 and 3 exist, use the following policy.

```json
{"active_version":"1","canary":{"version":"2","percent":25,"stable_error_percent":1,"min_samples":100},"fallback_version":"3","expected_revision":0}
```

Version 2 gets approximately 25% of unpinned requests. Supply a measured stable error rate in percent to enable rollback at **+2 percentage points**. The example fixes the baseline at 1%. Two failures in 100 leave the canary running, three stop the split. The gateway never estimates the stable rate from candidate traffic.

By default the window holds 100 candidate outcomes and evaluation starts at 20. Both error guards require at least two failures. The independent absolute cap defaults to strictly over 10%. Set `max_p95_ms` for a latency guard. Inspect `GET ./deployment/health` or send `POST ./deployment/rollback` with the current `{"expected_revision":1}` to stop a split or restore the previous stable model. Stale changes return 409.

Under `/v1/models/{model}`, use `GET /versions/1/compare/2` for changed fields as ordered pairs. To retire an unused version, send `PUT /versions/3/archive` with `{"archived":true,"expected_revision":4}` using the latest revision. Active, candidate, fallback and previous stable versions are protected. A change advances the revision. New pins exclude archived versions, while an in-flight request keeps its chosen spare. List retired versions with `GET /versions?archived=true` and restore one by setting `archived` to false.

Export new PyTorch models in evaluation mode with `torch.export` and save them as `.pt2`. Give the batch dimension the full configured range. Existing TorchScript files use the legacy loader and may emit a deprecation warning. Register an export as a new version to preserve the original digest.

## Execution and failures

| Where | Behaviour |
| --- | --- |
| `api/` | Authenticates, enforces quotas and chooses a version once. Disallowed keys return 401/403, exhausted quota 429 and unavailable quota storage 503. |
| `serving/` | Each loaded version runs one calculation at a time per worker. Set `GATEWAY_BATCH_WINDOW_MS` above zero to group rows. `GATEWAY_QUEUE_BATCHES` sets waiting capacity in batches or enables a queue with a zero window. A full queue returns 503. |
| `serving/cache.py` | Set `cache_ttl_seconds` above zero only for deterministic, independent rows. Cache entries are tenant and model specific. Redis read failures bypass caching. |
| `reliability/` | Three consecutive failures open a version's circuit for 30 seconds by default. After cooldown, one half-open probe restores traffic on success or restarts cooldown on failure. Execution failure, execution timeout or an open circuit allows one compatible spare within `GATEWAY_TIMEOUT_SECONDS` (default 30). |
| `registry/` | Records candidate outcomes before fallback. A rescued request can still trigger rollback. Health reporting failures leave the prediction intact. |

Each worker reserves five threads for prediction lookups. Requests for the same model and pin that are ready together share one PostgreSQL read. The group closes before the query starts. Each caller chooses its own canary bucket, and the next group reads fresh deployment state. Only an absent registry name permits a local route.

Redis reads and writes can also share a round trip within one tenant, model and artifact identity. Each request keeps its own deadline and quota charge. A failed cache read falls back to computation. Registry outages and pool timeouts return 503 `registry_unavailable`. Failed quota checks return 503 `limits_unavailable` before cache access.

A failed execution returns 502, an open circuit 503 and an expired deadline 504 when no recovery succeeds. Match errors to responses using `X-Request-ID`. The `Server-Timing` header reports gateway time to response headers in milliseconds.

## Following a request

Search the `gateway.request` JSON lines on stderr for the response's `X-Request-ID`. Each record includes the route name, HTTP status, total milliseconds, `trace_id` and completed steps. A successful lookup identifies the model and selected version. A failed `primary` followed by `fallback` explains a rescued response. Steps appear in completion order and can overlap. A queue entry measures time from submission to dispatch. Matching `batch_id` values mean several callers shared one execution. Use Prometheus for execution counts.

The gateway generates its own request ID for routing. A single valid W3C `traceparent` can continue an upstream trace. The response returns `X-Trace-ID` even without an exporter. Gateway records omit raw URLs, headers, tenant IDs, inputs, outputs and exception text. Keep model and version names free of sensitive data. The demo disables Uvicorn's separate access log.

OpenTelemetry spans use the process tracer provider. To inspect them locally, replace the demo's Uvicorn command with the following. The optional SDK runs in a temporary uv environment. The console exporter writes to stdout.

```powershell
@'
import uvicorn
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
trace.set_tracer_provider(provider)
uvicorn.run("api.main:create_app", factory=True, host="127.0.0.1", access_log=False)
'@ | uv run --locked --all-extras --with "opentelemetry-sdk>=1.44,<1.46" python -
```

Look for `gateway.request` and its child spans. A queued `gateway.batch` links to each contributing attempt and owns one `gateway.execute` span. A direct call runs under the attempt itself. The execution span measures the wait for the backend reply. Native work can outlive a cancelled caller or a timeout.

## Prometheus and Grafana

Run Prometheus on the gateway host with `--config.file=monitoring/prometheus.yml`. It scrapes `GET /metrics` every 15 seconds at `127.0.0.1:8000`. Use the anonymous loopback demo or enable the commented authorization block with a private admin token file. A protected gateway rejects tenant keys. Keep the endpoint private.

Keep `alerts.yml` beside the configuration. If using containers, mount the whole `monitoring/` directory and change the target to an address reachable from Prometheus. Scrape each single-worker instance separately under the `inference-gateway` job. Counters reset on restart. Labels exclude model names, credentials, tenants and request IDs.

1. Check `promtool check config monitoring/prometheus.yml`, then start or reload Prometheus. Confirm the job is up in **Status → Targets**.
2. In Grafana, add a Prometheus data source pointing to the Prometheus server (for example `http://127.0.0.1:9090` on the same host). Under **Dashboards → New → Import**, upload [grafana-dashboard.json](monitoring/grafana-dashboard.json) and select that source.
3. Send predictions across at least two scrapes. Compare HTTP p50/p95/p99 with model time, throughput and physical batch size. Hits skip execution. Cache hit share counts repeated rows and excludes bypasses. A blank ratio means no eligible observations.

Prometheus evaluates [four rules](monitoring/alerts.yml) every 15 seconds. The last three use rolling five-minute estimates across the job. Tune these starting thresholds to your workload.

| Alert | Condition | Must persist |
| --- | --- | --- |
| GatewayTargetDown | A target fails scraping or the job disappears | 1 min |
| GatewayHighErrorRate | Over 5% HTTP 5xx with at least 100 predictions | 2 min |
| GatewayHighLatency | Time to response headers exceeds 500 ms at p95 with at least 100 predictions | 2 min |
| GatewayCanaryFailures | Over 10% failed attempts with at least 20 fresh canary attempts | 2 min |

Inspect **Alerts** in Prometheus for pending and firing rules. Grafana shows the firing count. A candidate can fail while its spare returns 200. Check the deployment health endpoint for the per-model rollback decision. Rules only report conditions. External notifications require a separately configured Alertmanager.

## Measured CPU performance

On 26 December 2026, six CPU replicas served **83,854 valid responses at 1,047 requests/s** with a pooled p95 of **17.23 ms**. All eight 10-second windows exceeded 1,000 valid responses/s. These short runs measure gateway overhead on small models. They do not establish sustained production capacity or chat throughput.

### HTTP throughput across six replicas

Locust 2.37.14 sent one row per POST directly to the replicas over a Docker network on Windows 11. Docker had 12 logical CPUs and 7.73 GiB of memory. The replicas shared PostgreSQL and Redis, with anonymous access, a 4 ms batching window and a combined limit of 128 in-flight requests. The registry was empty, so requests checked PostgreSQL and then used local models.

| Workload | Sent/s | Valid/s | Valid responses | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| ONNX | 1,049.30 | 1,048.38 | 20,986 | 15.13 | 17.08 |
| PyTorch | 1,048.95 | 1,048.05 | 20,979 | 16.79 | 18.67 |
| ONNX, mixed cache | 1,047.65 | 1,046.64 | 20,953 | 17.05 | 23.03 |
| PyTorch, mixed cache | 1,046.80 | 1,045.76 | 20,936 | 18.15 | 24.90 |

Each row pools two 10-second windows after two seconds of warmup per window. The generator targeted 1,050 requests/s across all replicas and missed 146 of 84,000 scheduled arrivals. All sent requests succeeded. The mixed workloads recorded 20,946 Redis hits, 20,943 misses and zero bypasses. Valid/s includes time to finish outstanding requests. Percentiles use the nearest rank of the pooled samples.

### Classifier latency on one worker

At 100 requests/s, the ONNX classifier returned all 8,000 expected labels across both modes and both repeats. The cache profile cycled four primed keys. All 4,000 cached replies carried `X-Cache: HIT` and matched the Redis hit counters.

| Window | Uncached p95, runs 1 / 2 | Cache-hit p95, runs 1 / 2 |
| --- | ---: | ---: |
| 0 ms | 3.22 / 3.27 ms | 3.16 / 3.14 ms |
| 4 ms | 7.41 / 7.57 ms | 3.10 / 3.14 ms |

At this rate, arrivals were usually 10 ms apart. Waiting 4 ms added latency without combining rows. A cache hit skipped the queue. At 10 requests/s all 400 uncached calls succeeded.

### What batching buys under load

The Windows in-process comparison kept the model, queue and concurrency fixed. Each wave had 32 independent one-row calls. After five warmup waves, each pass measured 100 waves. The order was 0, 4, 4, 0 ms, giving 6,400 checked outputs per mode per backend. This isolates model serving from HTTP, PostgreSQL and Redis.

| Backend | Single requests/s | Batched requests/s | Gain |
| --- | ---: | ---: | ---: |
| ONNX Runtime | 3,994.70 | 22,856.89 | 5.72× |
| PyTorch export | 2,881.15 | 17,663.21 | 6.13× |

One HTTP worker **saturated** at the 1,000 requests/s target. With a 4 ms window, the worker averaged about 7.9 rows per execution, but its queue still filled. The client sent 699–725 requests/s depending on the case. Compare valid throughput together with rejections.

| Backend | Valid/s at 0 ms | Valid/s at 4 ms | Rejected at 4 ms |
| --- | ---: | ---: | ---: |
| ONNX | 32.35 | 263.29 | 9,209 / 14,507 |
| PyTorch | 20.81 | 189.83 | 10,159 / 13,982 |

### Failure and recovery

In a separate one-batch queue exercise, 11 of 12 concurrent requests received a busy response. A follow-up succeeded 522 ms after the burst began. With required services stopped, the gateway returned 503. The first valid response followed the Redis restart command by 397 ms and the PostgreSQL restart command by 410 ms. These are individual observations.

## Reproduce the results

Run `uv run --locked --all-extras ruff check .`, `uv run --locked --all-extras ruff format --check .` and `uv run --locked --all-extras pytest -q -rs`. Set `GATEWAY_TEST_DATABASE_URL` to a migrated disposable database and `GATEWAY_TEST_REDIS_URL` to an isolated Redis instance to include integration cases.

After the [local setup](#local-demo-without-docker), run the first two commands for the in-process comparison. The last two commands build disposable Docker stacks for the 20 single-worker and eight six-replica HTTP cases. They run Locust in a container.

```powershell
uv run --locked --all-extras python -m load_tests.baseline --capacity --model affine
uv run --locked --all-extras python -m load_tests.baseline --capacity --model affine-torch
python -m load_tests.benchmark --goals --seconds 10 --repeats 2
python -m load_tests.benchmark --goals --workers 6 --seconds 10 --repeats 2
```

Omit `--goals` on one worker for the full 48-case matrix at 10, 100 and 1,000 target requests/s. Use `--workers 4` alone for a separate 1,000 requests/s scaling run. The affine models share weights, a maximum batch of eight and 32 waiting places. Mixed-cache runs alternate primed and unique inputs with a 300-second TTL. Repeats reverse the window order and use fresh cache namespaces.

Each run writes `summary.csv`, configuration, machine details and raw JSONL samples to a new folder under `load_tests/raw/`.

- Compare `sent_rps` with `ok_rps`, `busy` and `skipped`. The generator counts delayed starts and exhausted client slots separately. Percentiles exclude busy responses. Incorrect predictions and unexpected errors invalidate the run.
- Use `runs`, `rows_per_run` and `worker_requests` to check physical executions and traffic distribution. The classifier’s `hit_p95_ms` uses confirmed cache hits only. Cache timeouts and other read errors explain bypassed rows.
- Compare `registry_calls`, `cache_read_calls` and `cache_write_calls` with eligible requests. Each shared read or write counts once. CPU seconds and resident memory sum across replicas. Individual memory peaks can occur at different times.
