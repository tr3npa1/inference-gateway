# Inference Gateway

Inference Gateway is an HTTP service for routing model requests across heterogeneous inference
runtimes. The current package exposes process health and defines the Python contracts for a
loaded backend. The model-serving API and deployment design are specified in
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

Readiness returns HTTP 503 outside the application lifespan. At this stage it covers the gateway
process only. Both endpoints run locally without a database, model artifacts or a GPU.
OpenAPI is available at `/openapi.json` and interactive documentation at `/docs`.

## Development checks

```shell
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
```
