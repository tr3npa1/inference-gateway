# Inference Gateway

Inference Gateway is an HTTP service for routing model requests across heterogeneous inference
runtimes. It serves FP32 tensor models with ONNX Runtime and PyTorch, exposes process
health, and reports the deployment used for each prediction. The deployment design is in
[Architecture](docs/architecture.md).

## Run locally

From the repository root, use Python 3.12 and uv. On a fresh checkout without a lockfile,
run `uv lock` once and retain `uv.lock`. With the lockfile present, use the following commands.

```shell
uv sync --locked
uv run --locked uvicorn inference_gateway.main:create_app --factory --host 127.0.0.1 --port 8000
```

| Endpoint | Successful response | Meaning |
| --- | --- | --- |
| `GET /health/live` | `{"status":"alive"}` | The HTTP process can respond. |
| `GET /health/ready` | `{"status":"ready"}` | Application startup has completed. |

Readiness returns HTTP 503 outside the application lifespan. If a manifest is configured,
startup must load and warm every listed deployment before readiness succeeds. Without a
manifest, registered versions can serve traffic through the database-backed router. A database
and GPU are optional for manifest deployments.
With no access policy, both health checks work but model endpoints return 503. Configure
[protected access](#protected-access) for shared deployments. The examples below use an
explicit anonymous mode for trusted, loopback-only development.

By default the gateway exposes the OpenAPI schema at `/openapi.json`, Swagger UI at
`/docs`, and ReDoc at `/redoc`. To disable all three, set the environment variable
`GATEWAY_DOCS_ENABLED=false` before starting Uvicorn. In PowerShell, use
`$env:GATEWAY_DOCS_ENABLED = "false"`. Restart the process to apply a change.

## Serve the example models

The following PowerShell commands prepare two equivalent CPU models without training or
downloading weights. Run them from the repository root with an up-to-date lockfile.

```powershell
uv sync --locked --all-extras
uv run --locked --all-extras python examples/prepare_tensor_fixture.py
$env:GATEWAY_MODEL_MANIFEST = (Resolve-Path artifacts/affine/models.json).Path
$env:GATEWAY_ALLOW_ANONYMOUS = "true"
uv run --locked --all-extras uvicorn inference_gateway.main:create_app --factory --host 127.0.0.1 --port 8000
```

In a second PowerShell terminal, send a prediction to each deployment.

```powershell
foreach ($model in 'affine', 'affine-torch') {
    $url = "http://127.0.0.1:8000/v1/models/$model/predict"
    Invoke-RestMethod -Method Post -Uri $url -ContentType 'application/json' -Body '{"input":[1,2,3,4],"version":"1"}' | ConvertTo-Json -Depth 5
}
```

Both outputs should be `[5.0,-1.0]`. The execution record identifies the backend and version.
For an explicit batch, post `{"inputs":[[1,2,3,4],[0,0,0,0]]}` to the same URL with the
suffix `/predict-batch` in place of `/predict`. Results preserve input order.

### Model manifest

The generated `artifacts/affine/models.json` is a working example. Each key names a deployment
with one active version. Artifact paths resolve relative to the manifest. Supply trusted local
artifacts. Select `onnx` for an ONNX graph or `pytorch` for a saved TorchScript module.
Each takes one FP32 tensor and returns one FP32 tensor. Configure the per-sample
`input_shape` and `output_shape` without the leading batch axis. Clients send and receive
flat row-major samples. For example, shape `[2,3]` consumes six values per sample.
The `input_contract` and `output_contract` identifiers name the meaning of those values,
including feature order and preprocessing conventions.

Set `max_batch_size` to 1 for a fixed batch-one artifact. For variable batches, set it to the
largest supported batch up to 64. Warmup checks batch one and the configured maximum.
Set `device` to `cpu` (default) or `cuda:0` with a compatible runtime installation.
The ONNX extra installs the CPU runtime. CUDA requires an ONNX Runtime build with the CUDA
execution provider. PyTorch CUDA requires a CUDA-enabled PyTorch build.

### Prediction behavior

Each request has an `X-Request-ID` header in the response and a matching `request_id` in
the prediction or error body. Unknown models or pinned versions return 404. Malformed
requests return 422. A valid batch envelope can carry individual sample-width errors
alongside successful predictions. A runtime failure fails the request with 502, a busy
deployment returns 503, and an expired inference deadline returns 504.
`GATEWAY_TIMEOUT_SECONDS` defaults to 30. Each deployment has one execution slot.
An explicit batch is split at the artifact's declared maximum. Each HTTP batch accepts
up to 64 samples and 4,194,304 scalar values in each direction.

### Protected access

Start a private Redis server as in the caching example. In the shell with the example
manifest, create an access file outside version control. The following local demo generates
a random API key and writes only its SHA-256 digest to the file. Keep the original key
private. Supply it over HTTPS outside loopback. Never put it in a URL.

```powershell
Remove-Item Env:GATEWAY_ALLOW_ANONYMOUS -ErrorAction SilentlyContinue
$env:GATEWAY_REDIS_URL = "redis://127.0.0.1:56379/0"
$env:GATEWAY_ACCESS_FILE = Join-Path $PWD "artifacts\access.json"
if (Test-Path -LiteralPath $env:GATEWAY_ACCESS_FILE) { throw "Choose a new file to preserve your existing policy." }
$env:GATEWAY_LIMIT_NAMESPACE = "local-demo"
$key = uv run --locked --all-extras python -c "import secrets; print(secrets.token_hex(32))"
if ($LASTEXITCODE -ne 0 -or !$key) { throw "Key generation failed" }
$sha = [Security.Cryptography.SHA256]::Create()
$digest = [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::ASCII.GetBytes($key))).Replace('-', '').ToLowerInvariant()
$sha.Dispose()
@{tenants = @(@{name = "demo"; key_sha256 = $digest; models = @("affine"); requests_per_minute = 10; rows_per_day = 500})} |
    ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 $env:GATEWAY_ACCESS_FILE
```

Keep this shell open. Start the server in a second terminal from the same directory.

```powershell
$env:GATEWAY_MODEL_MANIFEST = (Resolve-Path artifacts/affine/models.json).Path
$env:GATEWAY_ACCESS_FILE = (Resolve-Path artifacts/access.json).Path
$env:GATEWAY_REDIS_URL = "redis://127.0.0.1:56379/0"
$env:GATEWAY_LIMIT_NAMESPACE = "local-demo"
uv run --locked --all-extras uvicorn inference_gateway.main:create_app --factory --host 127.0.0.1 --port 8000
```

Send the request from the first shell.

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/models/affine/predict -Headers @{Authorization = "Bearer $key"} -ContentType application/json -Body '{"input":[1,2,3,4]}'
```

Add one entry per tenant. A model grant covers all its versions. For registry and
deployment operations, set a separate top-level `admin_sha256` digest and use the
corresponding administrator key. Without it management is disabled in protected mode.
Restart all workers together after editing the policy. Health and enabled docs stay public.

Missing or invalid credentials return 401. An authenticated key outside its role or model
grant receives 403. Each accepted prediction spends one request and one unit per submitted
row, including hits, repeats and wrong-width items. A 429 response distinguishes
`rate_limited` from `quota_exceeded`. Respect `Retry-After` in seconds. A batch larger
than the entire daily allowance must shrink. If usage cannot be checked, the gateway
returns 503. See [accounting and failure behavior](docs/architecture.md#access-and-usage-limits).

### Optional prediction caching

Enable caching only for deterministic models whose rows are independent of their
neighbors. Keep each model in one self-contained artifact. A missing or zero
`cache_ttl_seconds` disables caching for that deployment. A missing `GATEWAY_REDIS_URL`
disables caching for the entire gateway.

For a local example, add `"cache_ttl_seconds": 60` to the `affine` entry of the generated
manifest. Start a private development Redis instance and relaunch the gateway from the
same PowerShell session where you set the manifest path.

```powershell
docker run --rm --detach --name gateway-cache --publish 127.0.0.1:56379:6379 redis:7.4-alpine
$env:GATEWAY_REDIS_URL = "redis://127.0.0.1:56379/0"
$env:GATEWAY_CACHE_NAMESPACE = "local-demo-v1"
uv run --locked --all-extras uvicorn inference_gateway.main:create_app --factory --host 127.0.0.1 --port 8000
```

Run this in another terminal. The first request should miss and the second should hit.

```powershell
1..2 | ForEach-Object {
    $reply = Invoke-WebRequest -UseBasicParsing -Method Post -ContentType application/json -Body '{"input":[1,2,3,4]}' -Uri http://127.0.0.1:8000/v1/models/affine/predict
    $reply.Headers['X-Cache']
    $reply.Content
}
```

Each response has a new request ID. `PARTIAL` means some valid rows came from Redis.
`BYPASS` means a read failed or took too long. A failed write leaves the prediction
intact. Disabled caching omits the header. Stop the example with `docker stop gateway-cache`.

For registered models, set the lifetime when registering an immutable version.
Use a distinct namespace per trusted environment. Change it when external preprocessing
or runtime changes could alter outputs. Protected cache entries include the verified
tenant name. Anonymous mode uses one shared cache scope and bypasses all access checks.

### Cross-request tensor batching

Set `GATEWAY_BATCH_WINDOW_MS` before starting the gateway to collect compatible rows from
overlapping single and explicit batch requests. For example, in PowerShell:

```powershell
$env:GATEWAY_BATCH_WINDOW_MS = '2'
```

The value is a finite, nonnegative number of milliseconds. The default of zero disables
collection. A deployment with `max_batch_size = 1` also skips collection. Each loaded
ONNX or PyTorch version uses its own collector. Size is capped by the deployment specification.
A full group runs as soon as its execution slot is available. A partial group uses the oldest
row's collection cutoff, or starts earlier if waiting would reach a participating deadline.
Time spent behind an active execution still counts against each request's deadline.

### Queue capacity and overload

Set `GATEWAY_QUEUE_BATCHES` to a positive integer before startup to enable a bounded,
first-in, first-out queue for every loaded model version in each worker.

```powershell
$env:GATEWAY_QUEUE_BATCHES = '1'
```

Waiting capacity equals `GATEWAY_QUEUE_BATCHES * max_batch_size` rows. A model that can
run eight rows together with the setting above can hold eight waiting rows in addition
to its active calculation. With a zero collection window, each submitted chunk runs
separately in arrival order. A single-row model can also queue work.

If the setting is omitted, models collecting rows can hold two batches' worth of waiting
rows. Other models reject overlapping work while their execution slot is occupied.
An incoming chunk must fit in full. Otherwise the gateway returns HTTP 503 with
`backend_busy` and the request ID. The client can retry later. A caller whose deadline
expires receives HTTP 504. Other callers sharing the calculation can still finish.

### Prediction deadlines and shutdown

`GATEWAY_TIMEOUT_SECONDS` defaults to 30 seconds. The budget starts at HTTP entry and
covers reading the prediction body, choosing a version, waiting for capacity and running
all chunks of the prediction. An expired request returns `504 deadline_exceeded` with its
request ID. Disconnecting stops delivery to that caller. A running model keeps its slot
until the calculation finishes, even if nobody is waiting for its output.

When application shutdown begins, readiness returns 503. Predictions still waiting in
the queues are refused. Active calculations finish before their models are released.

### Circuit breakers and execution timeouts

Each loaded version in a worker has its own circuit breaker. Add the following optional
fields to the manifest entry or version registration. Existing entries use these defaults.

| Field | Default | Meaning |
| --- | --- | --- |
| `failure_threshold` | 3 | Consecutive failed model calculations that open the circuit. |
| `cooldown_seconds` | 30 | Minimum pause before one new calculation can check recovery. |
| `execution_timeout_seconds` | 30 | Time allowed for each dispatched model calculation. |

The failure threshold is a positive integer. Both durations must be positive and finite.
Each physical batch counts once. While the circuit is open, requests needing the model
receive `503 circuit_open` with a `Retry-After` hint in seconds. Complete cache hits
remain available. After the pause the first eligible calculation serves as the recovery
probe. Success resumes normal traffic. Failure starts a new pause.

The request deadline still includes all stages of a prediction. A caller that leaves early
does not count as a model failure. A model execution timeout returns `504 execution_timeout`
to callers still waiting. It keeps the execution slot occupied until the underlying
calculation finishes. A stuck native call can require restarting that worker.

### Optional fallback

An operator can approve one other version of the same model. The gateway tries it once
when the primary calculation fails, exceeds its execution timeout or encounters an open
circuit. Only unpinned predictions qualify. A full queue still returns 503. Both versions
must use FP32, identical per-sample shapes and identical input and output contract IDs.
Verify that those IDs actually mean the same feature order, preprocessing and output
interpretation before enabling fallback. Use models that are safe to run twice.

For the generated example, create a separate manifest beside the original before starting
the server. This makes the PyTorch artifact version 2 of `affine` for the demo.

```powershell
$models = Get-Content artifacts/affine/models.json -Raw | ConvertFrom-Json
$spare = $models.'affine-torch'
$spare.version = '2'
$models.affine | Add-Member -NotePropertyName fallback -NotePropertyValue $spare
$json = @{affine = $models.affine} | ConvertTo-Json -Depth 6
$env:GATEWAY_MODEL_MANIFEST = Join-Path $PWD 'artifacts/affine/with-fallback.json'
[IO.File]::WriteAllText($env:GATEWAY_MODEL_MANIFEST, $json)
```

Both versions warm at startup. Send `{"input":[1,2,3,4]}` to let the gateway choose.
If the spare answers, `execution.version` is `"2"`, `backend` is `"pytorch"` and
`fallback_used` is true. An explicit pin to either version disables substitution and
reports false on success. For a batch, all valid rows use the same final version.
The request keeps its original deadline and pays its quota once.
See [registry configuration](docs/registry.md#approve-a-fallback-version) for PostgreSQL
and [failure handling](docs/architecture.md#fallback-routing) for the exact retry rules.

## Development checks

```shell
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
```

For real-runtime tests, use `uv run --locked --all-extras pytest -q -rs`. The suite generates
both artifacts in a temporary directory and exercises them through the HTTP API.

## PostgreSQL model registry

The registry verifies a local artifact's SHA-256 and records its size and runtime settings.
Activate a registered version to serve it by default, or specify a version in a prediction.
See the [registry setup and API examples](docs/registry.md) and the
[manual routing checks and CPU baseline](docs/registry.md#verify-routing-and-record-a-cpu-baseline).
