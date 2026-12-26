"""Run repeatable Locust comparisons on a disposable Docker Compose project."""

import argparse
import csv
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

LOCUST = "locustio/locust:2.37.14"
ROOT = Path(__file__).resolve().parents[1]


def run(*args, capture=False, **kwargs):
    return subprocess.run(
        args, cwd=ROOT, check=True, text=True, stdout=subprocess.PIPE if capture else None, **kwargs
    ).stdout


def models(image):
    root = "/app/artifacts/affine/"
    specs = json.loads(
        run("docker", "run", "--rm", image, "cat", root + "models.json", capture=True)
    )
    for name, spec in list(specs.items()):
        spec["artifact"] = root + spec["artifact"]
        specs[name + "-cached"] = spec | {"cache_ttl_seconds": 300}
    return specs


def configure(override, specs, window, namespace):
    settings = {
        "GATEWAY_MODEL_MANIFEST": "/tmp/bench.json",
        "GATEWAY_BATCH_WINDOW_MS": str(window),
        "GATEWAY_QUEUE_BATCHES": "4",
        "GATEWAY_CACHE_NAMESPACE": namespace,
    }
    mount = {"source": "bench_manifest", "target": "/tmp/bench.json"}
    config = {
        "configs": {"bench_manifest": {"content": json.dumps(specs)}},
        "services": {"gateway": {"environment": settings, "configs": [mount]}},
    }
    override.write_text(json.dumps(config, indent=2))


def workload(workers, goals, repeat):
    if goals and workers == 1:
        return [
            (10, "classifier"),
            (100, "classifier"),
            (100, "classifier-cached"),
            (1000, "affine"),
            (1000, "affine-torch"),
        ]
    rates = (10, 100, 1000) if workers == 1 else (1050 if goals else 1000,)
    suffixes = ("", "-cached") if repeat % 2 else ("-cached", "")
    return [
        (rate, model + suffix)
        for rate in rates
        for model in ("affine", "affine-torch")
        for suffix in suffixes
    ]


def benchmark(seconds, repeats, workers=1, goals=False):
    project = "bench" + uuid4().hex[:12]
    image = project + "-gateway"
    folder = ROOT / "load_tests" / "raw" / project
    folder.mkdir(parents=True)
    print(f"Results: {folder}", flush=True)
    base = ["docker", "compose", "-p", project, "-f", "compose.yaml"]
    env = dict(os.environ, GATEWAY_PORT="0", PROMETHEUS_PORT="0")
    env.pop("GATEWAY_LLM_MODEL", None)
    source = Path(__file__).with_name("locustfile.py").read_text(encoding="utf-8")
    client = ["docker", "run", "--rm", "-i", "--network", project + "_default"]
    client.extend(["--entrypoint", "python", LOCUST, "-u", "-"])
    start = ["up", "--no-build", "--pull", "never", "--wait", "--wait-timeout", "180"]
    run(*base, "pull", "--policy", "missing", "db", "redis", env=env)
    run(*base, "build", "gateway", env=env)
    try:
        specs = models(image)
        cases = workload(workers, goals, 1)
        specs = {name: specs[name] for _, name in cases}
        meta = {
            "utc": datetime.now(UTC).isoformat(),
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "locust": LOCUST,
            "seconds": seconds,
            "repeats": repeats,
            "warmup_s": 2,
            "workers": workers,
            "cases": cases,
            "max_inflight": 128,
            "timer_grace_ms_at_1000_rps": 1,
            "docker_cpus_memory_bytes": json.loads(
                run("docker", "info", "--format", "[{{.NCPU}},{{.MemTotal}}]", capture=True)
            ),
            "gateway_image": run(
                "docker", "image", "inspect", image, "--format", "{{.Id}}", capture=True
            ).strip(),
        }
        (folder / "run.json").write_text(json.dumps(meta, indent=2))
        with (folder / "summary.csv").open("w", newline="") as out:
            writer = None
            for rep in range(1, repeats + 1):
                windows = (0, 4) if rep % 2 else (4, 0)
                for window in windows if workers == 1 else (4,):
                    label = f"r{rep}-{window}ms"
                    override = folder / (label + ".json")
                    configure(override, specs, window, project + label)
                    compose = [*base, "-f", str(override)]
                    hosts = []
                    if workers == 1 or rep == 1:
                        # Only one process should apply migrations to an empty database.
                        run(*compose, *start, "gateway", env=env)
                    if workers > 1:
                        run(*compose, *start, "--scale", f"gateway={workers}", "gateway", env=env)
                        ids = run(*compose, "ps", "-q", "gateway", capture=True, env=env).split()
                        template = "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}"
                        hosts = run(
                            "docker", "inspect", "--format", template, *ids, capture=True
                        ).split()
                        if len(hosts) != workers or len(set(hosts)) != workers:
                            raise RuntimeError("Expected one address for each gateway replica")
                    print(
                        f"Repeat {rep}/{repeats}, {workers} worker(s), window {window} ms",
                        flush=True,
                    )
                    print("Model Target Sent/s OK/s p95_ms Busy", flush=True)
                    order = workload(workers, goals, rep)
                    result = run(
                        *client, str(seconds), json.dumps(order), *hosts, input=source, capture=True
                    )
                    (folder / (label + ".jsonl")).write_text(result)
                    if len(result.splitlines()) != len(cases):
                        raise RuntimeError("Incomplete workload matrix")
                    for line in result.splitlines():
                        row = json.loads(line)
                        row.pop("samples")
                        summary = {"repeat": rep, "window_ms": window, **row}
                        if writer is None:
                            writer = csv.DictWriter(out, fieldnames=summary)
                            writer.writeheader()
                        writer.writerow(summary)
                    out.flush()
    finally:
        run(*base, "down", "--volumes", "--remove-orphans", env=env)
        run("docker", "image", "rm", image)
    print(f"Results: {folder}")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--workers", type=int, choices=(1, 4, 6), default=1)
    parser.add_argument(
        "--goals", action="store_true", help="Classifier and batching checks or scaled throughput"
    )
    args = parser.parse_args()
    if not 1 <= args.seconds <= 300 or args.repeats < 1:
        parser.error("Choose 1-300 seconds and at least one repeat")
    benchmark(args.seconds, args.repeats, args.workers, args.goals)
