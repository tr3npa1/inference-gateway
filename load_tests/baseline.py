"""Measure serial HTTP overhead or saturated in-process serving on the affine fixtures."""

import argparse
import asyncio
import json
import platform
from collections.abc import Awaitable, Callable
from importlib.metadata import version
from math import ceil
from pathlib import Path
from time import perf_counter

import httpx

from registry.model_registry import VersionRecord, verify_artifact
from serving.tensor import Deployment, TensorBackend


async def capacity(root: Path, model: str):
    """Keep the same queue, artifact and 32 concurrent one-row calls in both modes."""
    spec = Deployment.model_validate(json.loads((root / "models.json").read_text())[model])
    rows = [[i, 2, 3, 4] for i in range(32)]
    expected = [[i + 4, -1] for i in range(32)]
    totals = {0: 0.0, 4: 0.0}
    for window in (0, 4, 4, 0):
        backend = TensorBackend.load(
            spec, root / spec.artifact, batch_window_ms=window, queue_batches=4
        )
        try:
            for wave in range(105):
                if wave == 5:
                    start = perf_counter()
                deadline = asyncio.get_running_loop().time() + 30
                outputs = await asyncio.gather(
                    *(backend.infer(row, deadline=deadline) for row in rows)
                )
                if outputs != expected:
                    raise RuntimeError("Invalid capacity result")
            totals[window] += perf_counter() - start
        finally:
            await backend.aclose()
    rates = {ms: 2 * 100 * len(rows) / elapsed for ms, elapsed in totals.items()}
    print(
        f"{model} in process, 6400 per mode. 0 ms {rates[0]:.2f}/s, 4 ms {rates[4]:.2f}/s, "
        f"batching {rates[4] / rates[0]:.2f}x"
    )
    return rates[4] / rates[0]


async def measure(call: Callable[[], Awaitable[list[float]]], warmup: int, count: int) -> dict:
    samples = []
    for index in range(warmup + count):
        if index == warmup:
            started = perf_counter()
        before = perf_counter()
        output = await call()
        milliseconds = (perf_counter() - before) * 1000
        if output != [5.0, -1.0]:
            raise ValueError("Fixture prediction differs from reference")
        if index >= warmup:
            samples.append(milliseconds)
    elapsed = perf_counter() - started
    ordered = sorted(samples)
    return {
        "latency_ms": samples,
        "percentiles_ms": {f"p{p}": ordered[ceil(p * count / 100) - 1] for p in (50, 95, 99)},
        "requests_per_second": count / elapsed,
    }


async def measure_version(
    client: httpx.AsyncClient, args: argparse.Namespace, pin: str, kind: str
) -> dict:
    base = f"/v1/models/{args.model}"
    reply = await client.get(f"{base}/versions/{pin}")
    reply.raise_for_status()
    spec = VersionRecord.model_validate(reply.json())
    if spec.backend != kind or spec.device != "cpu":
        raise ValueError(f"Expected version {pin} to use {kind} on CPU")
    verify_artifact(args.root, spec)
    backend = TensorBackend.load(spec, args.root / spec.artifact)

    async def direct() -> list[float]:
        deadline = asyncio.get_running_loop().time() + 30
        return await backend.infer([1, 2, 3, 4], deadline=deadline)

    async def gateway() -> list[float]:
        payload = {"input": [1, 2, 3, 4], "version": pin}
        response = await client.post(f"{base}/predict", json=payload)
        response.raise_for_status()
        body = response.json()
        if body["execution"]["version"] != pin or body["execution"]["backend"] != kind:
            raise ValueError("Gateway returned an unexpected deployment")
        return body["output"]

    try:
        return {
            "backend": kind,
            "sha256": spec.sha256,
            "direct_adapter": await measure(direct, args.warmup, args.requests),
            "gateway_http": await measure(gateway, args.warmup, args.requests),
        }
    finally:
        await backend.aclose()


async def run(args: argparse.Namespace) -> None:
    report = {
        "model": args.model,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("onnxruntime", "torch", "numpy", "httpx")},
        "warmup": args.warmup,
        "requests": args.requests,
        "concurrency": 1,
        "versions": {},
    }
    async with httpx.AsyncClient(base_url=args.url, timeout=30, trust_env=False) as client:
        for pin, kind in (("1", "onnx"), ("2", "pytorch")):
            report["versions"][pin] = await measure_version(client, args, pin, kind)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--capacity", action="store_true", help="Compare dynamic batching locally")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--root", type=Path, default=Path("artifacts/affine"))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("load_tests/raw/baseline.json"))
    options = parser.parse_args()
    if options.requests < 1 or options.warmup < 0:
        parser.error("Use at least one request and a nonnegative warmup")
    if options.capacity:
        if options.model not in ("affine", "affine-torch"):
            parser.error("Use affine or affine-torch for the in-process comparison")
        asyncio.run(capacity(options.root, options.model))
    else:
        asyncio.run(run(options))
