# Serving architecture

The current implementation includes the health API and the typed backend contracts in
`src/inference_gateway/serving.py`. The design below specifies how inference, deployment and
observability will use those contracts.

## Process and state ownership

| Component | Responsibility |
| --- | --- |
| FastAPI worker | Validate requests, authenticate tenants, resolve deployments, schedule inference and assemble responses. One event loop owns each worker's bounded queues. Synchronous tensor execution runs in dedicated, capacity-limited workers. |
| PostgreSQL | Own model versions, artifact digests, contract IDs, deployment policy and revision history. Change stable and canary state in one transaction with a revision check. |
| Redis | Share per-tenant rate limits and deterministic response caches. Resolve the deployment before cache lookup. Key cached outputs by tenant, immutable deployment identity, input and inference options. |
| Backend adapters | Own sessions, local worker resources or a reusable HTTP client. Report runtime capabilities after loading or probing the artifact. |
| Telemetry | Record request, routing, queue and execution spans. Use Prometheus histograms for latency and labeled counters for outcomes. Keep request IDs in traces and structured logs. Provision Grafana and a trace collector through Compose. |

Start deployment with one gateway process. Queue and execution limits apply per process.
The optional native service also enforces its own capacity across clients. Per-tenant
quotas and canary decisions that span gateway replicas require shared state.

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
| Edge Perception detector | Encoded image to BDD100K detections in original-image coordinates | One frame per model call. A bounded number of frames can occupy independent pipeline slots. |
| Local chat server | One conversation to a text completion | One upstream request per conversation, with bounded concurrency and an HTTP timeout. |

The tensor fixture computes `[x0 + 2*x1, x2 - x3]`. Its ONNX graph and PyTorch module
will use the same fixed weights and a variable leading dimension. It supports CPU parity,
ordering and scheduler tests without training or downloading weights. The detector contract
includes class-map order, box convention, orientation, preprocessing and thresholds. Matching
tensor shapes alone is insufficient for detector fallback.

One monotonic deadline covers queueing, cache access, inference and fallback. Across an HTTP
boundary, send the remaining duration and enforce the caller's original deadline locally.
If a caller cancels after native work starts, discard delivery and retain the execution
slot until the underlying operation finishes. At shutdown, stop admission, finish or fail
queued requests, drain active work, then close backend resources.

## Native detector integration

The integration target is a persistent HTTP wrapper built separately against the upstream
`edge_perception::core` CMake target. The gateway connects through an optional adapter.
The wrapper owns the model, uses one owner for the CUDA pipeline's submit/collect operations,
and correlates each ticket with its request. For CPU execution, one worker owns one
`InferenceEngine` and its mutable buffers. The gateway can use other deployments when
the optional service is offline.

The inspected detector accepts `[1, 3, 640, 640]` and produces `[1, 300, 6]` before
postprocessing. The upstream RTX 2060 test results give fused FP16 and INT8 mAP50–95
scores of 34.0120 and 33.2609 on the 0–100 scale. Precision changes therefore require an
offline quality decision. Online canary evaluation separately uses observed request errors
and latency over a window with a minimum sample count.

Register each detector artifact by digest and check the target platform, runtime and device
before activation. Preserve upstream source and dependency notices when packaging the native
service. The upstream NVIDIA permission covers the specified original runtime code. Weights,
SDKs and dataset imagery have separate terms. Load operator-supplied artifacts from
read-only mounts. Keep proprietary engine binaries and datasets out of the gateway package.

The primary sources for the integration are the
[pipeline header](https://github.com/tr3npa1/edge-perception-cpp/blob/7671913e2fd2587e043c21d1dbb371cf9b4441a7/include/gpu_pipeline.hpp),
[backend matrix](https://github.com/tr3npa1/edge-perception-cpp/blob/7671913e2fd2587e043c21d1dbb371cf9b4441a7/docs/backend_matrix.md),
[accuracy results](https://github.com/tr3npa1/edge-perception-cpp/blob/7671913e2fd2587e043c21d1dbb371cf9b4441a7/docs/results/accuracy.csv)
and [third-party notices](https://github.com/tr3npa1/edge-perception-cpp/blob/7671913e2fd2587e043c21d1dbb371cf9b4441a7/THIRD_PARTY_NOTICES.md).

## Deployment and verification

The base Compose environment will run the gateway, PostgreSQL and Redis. Profiles will
enable observability, a local chat server and the native detector. Unit and HTTP contract
tests run on CPU. Service integration tests will exercise real PostgreSQL and Redis.
Hardware-specific verification will load identified artifacts, warm each backend, run known
inputs and compare detections before enabling native routing.

Use the same encoded images and settings for native-service HTTP and gateway HTTP benchmarks.
Record client elapsed time, transport, decode, queue and engine timings with their measurement
boundaries. The existing engine benchmark begins at a decoded BGR frame. It serves as a
separate baseline. A stop/restart experiment will measure circuit opening, CPU fallback,
half-open probes and recovery with real processes.
