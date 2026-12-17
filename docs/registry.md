# PostgreSQL registry

A model owns a name. Each version records a tensor deployment specification, the relative
artifact path, a verified SHA-256 and its measured byte count. Activation selects the default
version for predictions and persists the selection across worker restarts.

The examples and baseline below assume a trusted loopback-only demo. In each server
shell set `$env:GATEWAY_ALLOW_ANONYMOUS = "true"` with no access file. Never expose
that server to other users. For [protected access](../README.md#protected-access),
send an administrator bearer key on all registry and deployment requests and a tenant
key on predictions.

## Local database

Run from the repository root in PowerShell. Use an existing PostgreSQL development database
or create one with Docker. The following example uses a new container and generates a password.
Keep the password for subsequent sessions. For an existing container, reuse its credentials.

```powershell
$registryPassword = [guid]::NewGuid().ToString('N')
docker run --name inference-gateway-pg -e "POSTGRES_PASSWORD=$registryPassword" -e POSTGRES_DB=gateway_dev -p 127.0.0.1:55432:5432 -d postgres:16
docker exec inference-gateway-pg pg_isready -U postgres -d gateway_dev
$env:GATEWAY_DATABASE_URL = "postgresql+psycopg://postgres:$registryPassword@127.0.0.1:55432/gateway_dev"
```

Apply migrations once the server accepts connections.

```powershell
uv run --locked alembic upgrade head
uv run --locked alembic current
```

## Register a fixture

In the same shell, prepare the files and start the gateway. The artifact directory must be
controlled by the operator. Registry writes validate bytes and store metadata. Runtime
compatibility is checked when a backend loads the artifact.

```powershell
uv run --locked --all-extras python examples/prepare_tensor_fixture.py
$env:GATEWAY_ARTIFACT_ROOT = (Resolve-Path artifacts/affine).Path
uv run --locked --all-extras uvicorn inference_gateway.main:create_app --factory --port 8000
```

Open a second PowerShell terminal at the repository root.

```powershell
$base = 'http://127.0.0.1:8000/v1/models'
Invoke-RestMethod -Method Post -Uri $base -ContentType application/json -Body '{"name":"affine"}'
$spec = (Get-Content artifacts/affine/models.json -Raw | ConvertFrom-Json).affine
$sha = (Get-FileHash artifacts/affine/affine.onnx -Algorithm SHA256).Hash.ToLowerInvariant()
$spec | Add-Member -NotePropertyName sha256 -NotePropertyValue $sha
Invoke-RestMethod -Method Post -Uri "$base/affine/versions" -ContentType application/json -Body ($spec | ConvertTo-Json -Depth 5)
Invoke-RestMethod "$base/affine/versions/1" | ConvertTo-Json -Depth 5
```

Creation returns 201. A duplicate model or version returns 409. A missing parent or requested
version returns 404. An invalid artifact returns 422. Catalog endpoints return 503 when
the registry is disabled. List models at `GET /v1/models` and versions at
`GET /v1/models/{model}/versions`. Both support `limit` and an exclusive `after` cursor.

## Test against PostgreSQL

Point the test URL at a migrated, disposable development database. Each run registers a
unique model and removes its own rows after checking restart persistence.

```powershell
$env:GATEWAY_TEST_DATABASE_URL = $env:GATEWAY_DATABASE_URL
uv run --locked --all-extras pytest -q -rs
```

## Stable version routing

PostgreSQL owns the default for every registered model. A model starts with an empty default
and revision zero. A prediction with an explicit `version` selects that immutable version.
An unpinned request uses the current default. Clearing the default suspends unpinned traffic.
Pins remain available for reproducibility. A registered name takes precedence over the
same name in the manifest, including while the registered model has no default.

| Request | Result |
| --- | --- |
| `GET /v1/models/{model}/deployment` | Current `active_version`, integer `revision` and `fallback_version` when configured. |
| `PUT /v1/models/{model}/deployment` | Requires `active_version` (a string or null) and `expected_revision`. Optional `fallback_version` names the approved spare. Success returns the persisted state. |
| Unknown pin or model | 404 with `version_not_found` or `model_not_found`. |
| No default for an unpinned prediction | 409 with `no_active_version`. |
| Stale deployment revision | 409 with `revision_conflict`. Read the latest state before deciding whether to change it. |
| Cold artifact fails verification or warmup | 422 with `invalid_artifact`. No default is published. |

A default change increments the revision once. Repeating the same selection with the current
revision leaves it unchanged. Each batch resolves its version once. In-flight requests keep
their original runner during a switch. Each worker verifies and warms a version on its first
use, then retains it until shutdown. Size the set of versions exercised to fit worker memory.
All workers require access to the same immutable artifact bytes under their configured roots.

## Approve a fallback version

Apply migration `0003_fallback_version` before starting the updated workers. Existing models
keep their current default and revision with fallback disabled. After registering versions
1 and 2 of the same model, use a deployment PUT to approve version 2 as the spare. In the
loopback demo, set `$deployment` to the model's deployment URL.

```powershell
$current = Invoke-RestMethod -Uri $deployment
$policy = @{active_version = '1'; fallback_version = '2'; expected_revision = $current.revision}
Invoke-RestMethod -Method Put -Uri $deployment -ContentType application/json -Body ($policy | ConvertTo-Json)
```

The worker verifies and warms the pair before publishing. Unknown versions return 404.
A spare without a primary, a repeated version or an incompatible interface returns
422 `invalid_fallback`. A failed update leaves the previous policy intact. The database
also requires a distinct version of the same model. Other workers load that exact spare
on first use. The [fallback rules](architecture.md#fallback-routing) apply to both routes.

The PUT replaces the whole selection. Omitting `fallback_version` or sending null clears
it. Changing either selection increments the shared revision once. Repeating the same
pair with the current revision keeps the revision unchanged. After a 409, review the
new policy before submitting another update.

## Verify routing and record a CPU baseline

Use the existing PostgreSQL container and its original database URL. In terminal A at the
repository root, set `GATEWAY_DATABASE_URL` as described above if this is a new session.
Start the existing container with `docker start inference-gateway-pg` if it is stopped.

```powershell
docker exec inference-gateway-pg pg_isready -U postgres -d gateway_dev
uv run --locked --all-extras alembic upgrade head
uv run --locked --all-extras alembic current
$env:GATEWAY_TEST_DATABASE_URL = $env:GATEWAY_DATABASE_URL
uv run --locked --all-extras ruff check .
uv run --locked --all-extras ruff format --check .
uv run --locked --all-extras pytest -q -rs
```

Confirm `0003_fallback_version (head)` and both Ruff checks. Set `GATEWAY_TEST_REDIS_URL`
to an isolated Redis instance as well for a full test run with no skips.
Use a separate fixture directory to preserve any previously registered artifacts.
For later benchmark runs against the same registrations, reuse these exact files.

```powershell
$fixtureDir = Join-Path 'artifacts' ('baseline-' + [guid]::NewGuid().ToString('N'))
uv run --locked --all-extras python examples/prepare_tensor_fixture.py --output $fixtureDir
$env:GATEWAY_ARTIFACT_ROOT = (Resolve-Path $fixtureDir).Path
$env:GATEWAY_ARTIFACT_ROOT
uv run --locked --all-extras uvicorn inference_gateway.main:create_app --factory --host 127.0.0.1 --port 8000
```

In terminal B at the repository root, enter the printed directory when prompted.
A fresh model name makes the following registration reusable on a populated development database.

```powershell
$rootDir = Read-Host 'Full fixture directory from terminal A'
$catalog = 'http://127.0.0.1:8000/v1/models'
$model = 'baseline-' + [guid]::NewGuid().ToString('N')
$base = "$catalog/$model"
$http = @{ ContentType = 'application/json'; ErrorAction = 'Stop' }
Invoke-RestMethod @http -Method Post -Uri $catalog -Body (@{ name = $model } | ConvertTo-Json)
$specs = Get-Content (Join-Path $rootDir 'models.json') -Raw | ConvertFrom-Json
foreach ($pair in @(@('affine','1'), @('affine-torch','2'))) {
    $spec = $specs.($pair[0])
    $spec.version = $pair[1]
    $file = Join-Path $rootDir $spec.artifact
    $digest = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant()
    $spec | Add-Member -NotePropertyName sha256 -NotePropertyValue $digest
    Invoke-RestMethod @http -Method Post -Uri "$base/versions" -Body ($spec | ConvertTo-Json -Depth 5)
}
$deployment = "$base/deployment"
Invoke-RestMethod @http -Method Put -Uri $deployment -Body '{"active_version":"1","expected_revision":0}'
Invoke-RestMethod @http -Method Put -Uri $deployment -Body '{"active_version":"2","expected_revision":1}'
Invoke-RestMethod @http -Method Post -Uri "$base/predict" -Body '{"input":[1,2,3,4]}' | ConvertTo-Json -Depth 5
Invoke-RestMethod @http -Method Post -Uri "$base/predict" -Body '{"input":[1,2,3,4],"version":"1"}' | ConvertTo-Json -Depth 5
$outFile = "benchmarks/raw/$model.json"
uv run --locked --all-extras python benchmarks/baseline.py --model $model --root $rootDir --output $outFile
$results = (Get-Content $outFile -Raw | ConvertFrom-Json).versions
foreach ($v in '1','2') {
    foreach ($path in 'direct_adapter','gateway_http') {
        $r = $results.$v.$path
        [pscustomobject]@{ Version = $v; Path = $path; p50_ms = $r.percentiles_ms.p50; p95_ms = $r.percentiles_ms.p95; p99_ms = $r.percentiles_ms.p99; RequestsPerSecond = $r.requests_per_second } | Format-Table -AutoSize
    }
}
```

The unpinned prediction should identify PyTorch v2 and the pinned prediction ONNX v1.
Both should return `[5.0, -1.0]`. The benchmark checks the known output on every call.
It measures a warmed local adapter and a pinned HTTP request for each backend on the same host.
The default workload uses five warmups and 100 sequential observations per path, with one
input per request. The JSON contains raw milliseconds, nearest-rank p50/p95/p99 and requests
per second, plus model fingerprints and client environment details. The direct path includes
adapter dispatch and tensor conversion. The HTTP path also includes registry lookup, transport,
JSON handling and execution-identity checks. These figures describe serial latency and throughput.
Keep the raw file for comparison with later runs under the same conditions.
