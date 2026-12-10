# Serving architecture

The current implementation serves single and explicit batch requests using ONNX Runtime
and PyTorch. PostgreSQL stores model versions and a revision-checked default for each
registered model. Workers resolve that default or an explicit pin on each request. A local
manifest supplies models outside the registry. Cross-request batching and local chat serving
are planned extensions.

## Process and state ownership

| Component | Responsibility |
| --- | --- |
| FastAPI worker | Validate requests, authenticate tenants, resolve deployments, schedule inference and assemble responses. One event loop owns each worker's bounded queues. Synchronous tensor execution runs in dedicated, capacity-limited workers. |
| PostgreSQL | Own model versions, artifact digests, contract IDs, deployment policy and revision history. Change stable and canary state in one transaction with a revision check. |
| Redis | Share per-tenant rate limits and deterministic response caches. Resolve the deployment before cache lookup. Key cached outputs by tenant, immutable deployment identity, input and inference options. |
| Backend adapters | Own sessions, local worker resources or a reusable HTTP client. Report runtime capabilities after loading or probing the artifact. |
| Telemetry | Record request, routing, queue and execution spans. Use Prometheus histograms for latency and labeled counters for outcomes. Keep request IDs in traces and structured logs. Provision Grafana and a trace collector through Compose. |

Start deployment with one gateway process. Queue and execution limits apply per process.
Per-tenant quotas and canary decisions that span gateway replicas require shared state.

## Inference API contract

| Operation | Planned contract |
| --- | --- |
| Single prediction | `POST /v1/models/{model}/predict` accepts one typed `input` and an optional explicit `version`. |
| Batch prediction | `POST /v1/models/{model}/predict-batch` accepts bounded, ordered `inputs` for one model and one optional version. Return one result or item error per position. Apply per-item quota accounting. |
| Registry | `POST /v1/models` registers a model. `POST /v1/models/{model}/versions` registers an immutable artifact with its digest, runtime configuration and contract IDs. |
| Deployment | `PUT /v1/models/{model}/deployment` selects stable and optional weighted candidate versions using an expected revision. `POST /v1/models/{model}/deployment/rollback` restores the prior eligible stable version. |

Successful inference carries a request ID, output, actual model and version, backend, runtime,
device, precision and fallback flag. Each successful batch item carries its own execution
identity. A pinned version is strict. For an unpinned call, fallback requires matching
input and output semantics and an explicitly permitted deployment and precision. Cache hits
preserve the identity of the producer. Error bodies carry a request ID, a stable code and
a client-safe message. Admission limits use 429, unavailable execution capacity uses 503,
and expired request deadlines use 504.

For the vector fixture, a prediction at `/v1/models/affine/predict` with
`{"version":"1","input":[1,2,3,4]}` has the following response contract.

```json
{
  "request_id": "c926b310-0f63-4043-b6e9-82b48f340382",
  "output": [5.0, -1.0],
  "execution": {
    "model": "affine",
    "version": "1",
    "backend": "onnx",
    "runtime": "ort-cpu",
    "device": "cpu",
    "precision": "fp32",
    "fallback_used": false
  }
}
```

## Execution contract

A loaded adapter provides `infer`, `is_ready` and `aclose`. Tensor adapters that can combine
inputs also provide `infer_batch`. The scheduler may pack inputs only if their deployment,
contract, shape, dtype and execution options match. A batchable adapter accepts all sizes
from one to its advertised maximum and returns results in input order.

| Deployment | Input and output | Scheduling |
| --- | --- | --- |
| ONNX Runtime or PyTorch tensor fixture | Four FP32 values per sample to two FP32 values | Dynamic tensor batches with a bounded window and an independent execution limit. |
| Local chat server | One conversation to a text completion | One upstream request per conversation, with bounded concurrency and an HTTP timeout. |

The tensor fixture computes `[x0 + 2*x1, x2 - x3]`. Its ONNX graph and PyTorch module
will use the same fixed weights and a variable leading dimension. It supports CPU parity,
ordering and scheduler tests without training or downloading weights.

One monotonic deadline covers queueing, cache access, inference and fallback. Across an HTTP
boundary, send the remaining duration and enforce the caller's original deadline locally.
If a caller cancels after backend execution starts, discard delivery and retain the execution
slot until the underlying operation finishes. At shutdown, stop admission, finish or fail
queued requests, drain active work, then close backend resources.

## Deployment and verification

The base Compose environment will run the gateway, PostgreSQL and Redis. Profiles will
enable observability and a local chat server. Unit and HTTP contract tests run on CPU.
Service integration tests will exercise real PostgreSQL and Redis.

Register each model artifact by digest and verify runtime compatibility before activation.
A deployment supplies its input and output contracts and declares its batch and concurrency
limits. Validate a deployment by comparing gateway results with direct backend execution on
the same inputs. Benchmark end-to-end latency and backend execution time separately.
