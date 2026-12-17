# Serving architecture

The current implementation serves single and explicit batch requests using ONNX Runtime
and PyTorch. PostgreSQL stores model versions and a revision-checked default for each
registered model. Workers resolve that default or an explicit pin on each request. A local
manifest supplies models outside the registry. Tensor deployments can combine overlapping
requests in a configurable collection window. Redis can reuse deterministic tensor rows.
Protected workers authenticate API keys and share tenant budgets. An operator can authorize
one compatible fallback version per model. Local chat serving is planned.

## Process and state ownership

| Component | Responsibility |
| --- | --- |
| FastAPI worker | Validate requests, authenticate tenants, resolve deployments, schedule inference and assemble responses. One event loop owns each worker's bounded queues. Synchronous tensor execution runs in dedicated, capacity-limited workers. |
| PostgreSQL | Own model versions, artifact digests, contract IDs, deployment policy and revision history. Change stable and canary state in one transaction with a revision check. |
| Redis | Store separate counters for each tenant and reuse deterministic outputs after version selection within that tenant. |
| Backend adapters | Own sessions, local worker resources or a reusable HTTP client. Report runtime capabilities after loading or probing the artifact. |
| Telemetry | Record request, routing, queue and execution spans. Use Prometheus histograms for latency and labeled counters for outcomes. Keep request IDs in traces and structured logs. Provision Grafana and a trace collector through Compose. |

Start deployment with one gateway process. Queue and execution limits apply per process.
Workers must agree on their access policy, Redis database and limit namespace.

## Access and usage limits

With neither access setting, model routes return `503 access_unconfigured`. For local
experiments only, `GATEWAY_ALLOW_ANONYMOUS=true` opens all routes and disables budgets.
With `GATEWAY_ACCESS_FILE`, the worker requires Redis configuration and rejects anonymous
mode, invalid policies and duplicate identities at startup. Use high-entropy bearer keys.
Keep only their SHA-256 digests in a protected JSON file. An administrator can manage
the shared catalog but cannot predict. A tenant can only predict against its allowed
model names, including explicit pins. Names must remain stable and must never be
reassigned while the previous tenant's cache or counters could survive.

Both route types check one Authorization header before parsing the body. After schema
validation and before version lookup, each prediction reserves one request and the
submitted row count. Hits, duplicate rows, width errors and later failures still count.
Invalid credentials, schema failures and rejected reservations spend nothing. Shared
models and their waiting lists remain per worker. There are no dedicated hardware
allocations or per-tenant queue guarantees. Use independent-row models for shared batching.

One Redis Lua script checks both counters before incrementing either. Fixed windows
start on first use and expire independently after 60 and 86,400 seconds. Adjacent
windows can allow bursts. The counter keys include a digest of `GATEWAY_LIMIT_NAMESPACE`
(default `default`) and tenant name, independent of cache invalidation and key rotation.
Keep this namespace stable. Each environment needs its own. Use a private Redis instance
with sufficient capacity and eviction disabled. Counter loss or a namespace change resets
budgets. A lost reply may leave a charge recorded. The client disables automatic retries.

A failed usage check returns `503 limits_unavailable` after at most 500 ms, subject to
the shorter overall prediction deadline (504). Optional prediction-cache failures after
admission still permit computation. Health reports worker startup, not Redis availability.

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

The loaded tensor backend owns an optional collector on its worker's event loop. Routing and
input validation complete before admission. A shared runner fixes the model, version, runtime,
device, precision, shape and contracts for each physical batch. Single predictions and valid
rows from explicit batch chunks can share an execution. The collector takes rows in arrival
order and delivers outputs through per-row futures. The oldest arrival sets the collection
cutoff. Reaching the size limit or an earlier request deadline can trigger immediate dispatch.
A single worker task owns native dispatch until the waiting area empties. Cancelling a caller
releases its pending delivery. A physical execution finishes before that worker starts another.

Each worker applies the queue budget separately to every loaded version. The waiting area
counts rows, including rows offered together by the batch endpoint. Its configured capacity
is the positive `GATEWAY_QUEUE_BATCHES` multiplier times the deployment's maximum batch size.
An already dispatched group occupies one execution slot outside that budget. The scheduler
checks and appends a whole chunk without yielding control. It reclaims cancelled and expired
rows before refusing a chunk that cannot fit. Rejection uses HTTP 503 and `backend_busy`.
Large HTTP batches submit chunks sequentially, so a later rejection can follow work already
completed for an earlier chunk. With zero collection time, the scheduler preserves each
chunk boundary. With a positive window it can combine consecutive rows up to the model limit.

The tensor fixture computes `[x0 + 2*x1, x2 - x3]`. Its ONNX graph and PyTorch module
will use the same fixed weights and a variable leading dimension. It supports CPU parity,
ordering and scheduler tests without training or downloading weights.

### Redis prediction cache

The gateway creates one asynchronous Redis client per process when a URL is configured.
Only deployments with a positive `cache_ttl_seconds` participate. Operators must opt in
only self-contained, deterministic artifacts whose outputs are independent of batch
composition. Both prediction routes validate input and resolve the actual version first.

Each key starts with `ig:v2:`. It hashes the cache namespace, verified tenant name
(JSON null for anonymous mode), model name, deployment
fingerprint and one row of little-endian FP32 values. The fingerprint covers the artifact
SHA-256, version, shapes, contracts, cache lifetime, device and runtime capabilities.
Registered models use their verified digest. Local files are hashed once when loaded.
Restart after replacing a local file. Rotate `GATEWAY_CACHE_NAMESPACE` (default `default`)
when other output-affecting settings change. Old keys expire without a global flush.

One MGET reads unique valid rows. Each value contains a 32-byte checksum over the key
and output bytes, followed by the FP32 output. Check length, checksum and finiteness
before reuse. Treat damaged entries as misses. Only missing rows enter the normal
scheduler. After all chunks succeed, pipeline SET commands with an expiry per row.
Hits do not extend that expiry. Concurrent misses in different requests can both run.
Responses restore original positions, including repeated rows and validation errors.
The gateway builds execution metadata and a new request ID for each caller.

Each read or write has at most 50 ms and at most one tenth of the remaining deadline.
A read failure runs the original rows. A write failure leaves the output usable. The
outer deadline and cancellation still apply. Redis availability does not gate readiness.
Use a trusted Redis instance since values contain model outputs. The checksum detects
accidental corruption. A tenant header supplied by the caller cannot select another
tenant's cached answers. Previous v1 entries expire naturally.

### Request lifetime

The HTTP middleware assigns an ID and an absolute deadline on the event loop's monotonic
clock. Prediction routes enforce the same deadline during body receipt, validation, version
lookup, queueing, all execution chunks and result preparation. Other routes do not use the
prediction timeout. Deadline expiry is reported as `504 deadline_exceeded`. A timeout stops
waiting for a synchronous database lookup or model call. It cannot terminate a running thread.

The prediction route reads the body once before listening for an ASGI disconnect. FastAPI
reuses the cached body for validation. A disconnect ends this prediction with an internal
499 status. A disconnected peer cannot receive a response. Leaving the request cancels
its outstanding row deliveries. The scheduler skips abandoned rows and keeps a shared
calculation alive for the remaining callers. The direct path shields its execution future
until the native call returns. Both paths retain the occupied slot.

On lifespan exit the application clears readiness and detaches its routing state. It stops
manifest queues, drains the registered versions under the loader lock and stops their queues.
Waiting rows receive `503 backend_busy`. New predictions receive `503 unavailable`. The exit
stack then waits for active calculations before releasing runners and disposing the engine.
The HTTP server may drain connections before it starts application shutdown.

### Circuit breaker ownership and recovery

Each loaded tensor backend owns a circuit breaker in its event loop. A different version,
model or worker has independent state. Restarting or reloading clears that state. The
settings come from the deployment specification and remain outside the cache fingerprint.
Readiness at the HTTP health endpoint still describes application startup.

| State | Admission and transition |
| --- | --- |
| Closed | Accept ordinary work. One successful calculation clears the failure streak. A failed or timed-out calculation increments it once, even for a batch shared by several callers. |
| Open | Reject queued work and new calculations. After the cooldown, the first eligible call with a free slot moves the circuit to half-open. |
| Half-open | Run one real prediction chunk directly. Reject competitors with 503. Success closes the circuit. A failed probe starts a full cooldown again. |

The transition to half-open and reservation of the slot run without yielding. There is no
background probe. A complete cache hit skips the breaker.
Partial hits still need a successful calculation for the missing rows. Authentication and
quota accounting remain ahead of routing, cache lookup and circuit admission.

The gateway measures execution from submission to the executor through output checks.
An execution error returns `502 backend_failure`. A model timeout returns
`504 execution_timeout`. A caller deadline returns `504 deadline_exceeded`. Disconnects,
admission errors and time in the queue do not count as failed model executions. A separate
task observes the underlying result if callers leave. A late result after an execution
timeout cannot reset the circuit, enter the cache or release capacity before the call ends.
If the cooldown ends while that thread is still running, the slot remains busy.
The circuit is local to the loaded runner. Startup and first-load failures still follow
the existing model-loading error path.

### Fallback routing

Each prediction resolves one primary and at most one approved spare under the same model
name. A version pin selects only that version. For a local manifest the spare is a nested
`fallback` deployment with a different version ID. The process loads both at startup,
stops both queues at shutdown and releases both runners. The fallback policy is excluded
from the primary cache fingerprint. For PostgreSQL the router reads the default and the
approved fallback version in the same query. If needed, it looks up that specific immutable
version even if a new policy has since been published. A registered name never borrows
a spare from a local manifest.

Both runners must agree on input and output contract IDs, exact sample shapes and FP32
precision. Batch limits, device and runtime can differ. Check compatibility when configuring
the pair and again before retrying. Operators are responsible for the semantic accuracy
of the contract IDs. Use side-effect-free inference, since a timed-out calculation can
finish after the spare has started.

| First outcome | Action |
| --- | --- |
| Success or complete cache hit | Return the primary's identity with `fallback_used=false`. |
| Model failure, execution timeout or open circuit | Try the configured spare once if unpinned, still serving and within the original deadline. Otherwise preserve the error. |
| Capacity rejection, expired request, disconnect, validation, admission or primary lookup failure | Keep the existing response or cancellation behavior. No retry. |
| Approved spare cannot load or fails the compatibility check | Return 503 `fallback_unavailable`. A registry connection failure still uses `registry_unavailable`. |
| Spare execution also fails | Return its normal error, including `Retry-After` for an open circuit. Stop here. |

The second attempt keeps the request ID, verified tenant, quota reservation and absolute
deadline. It uses the spare's own cache, queue, batch size, execution timeout and circuit.
If any primary chunk fails, discard its partial response and resolve **all** valid rows
through the spare, including any primary cache hits. Keep validation errors in their
original positions. The returned version, runtime, device, precision and cache header
describe the final producer. A cached spare answer still reports `fallback_used=true`
when reached through fallback. The next unpinned request starts with the primary again.

## Deployment and verification

The base Compose environment will run the gateway, PostgreSQL and Redis. Profiles will
enable observability and a local chat server. Unit and HTTP contract tests run on CPU.
Set `GATEWAY_TEST_DATABASE_URL` to a migrated PostgreSQL test database and
`GATEWAY_TEST_REDIS_URL` to an isolated Redis instance for the complete integration suite.

Register each model artifact by digest and verify runtime compatibility before activation.
A deployment supplies its input and output contracts and declares its batch and concurrency
limits. Validate a deployment by comparing gateway results with direct backend execution on
the same inputs. Benchmark end-to-end latency and backend execution time separately.
