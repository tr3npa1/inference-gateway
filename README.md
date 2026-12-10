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
