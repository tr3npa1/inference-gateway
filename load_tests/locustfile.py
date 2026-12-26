"""Locust workload for the isolated CPU gateway. The matrix driver runs this as a script."""

import json
import sys
from collections import Counter
from math import ceil
from time import perf_counter

from gevent import sleep
from gevent.pool import Pool
from locust import FastHttpUser, task
from locust.env import Environment


class Predictor(FastHttpUser):
    host = "http://gateway:8000"
    concurrency = 128
    network_timeout = 35
    model = "affine"

    @task
    def predict(self, value=1):
        if self.model.startswith("classifier"):
            # Class 1 wins when score 2 exceeds score 1. Exercise both decisions.
            row = [value, 1, value + 2 + 2 * (value % 2), 1]
            expected = [int(row[2] - row[3] > value + 2)]
        else:
            row, expected = [value, 2, 3, 4], [value + 4, -1]
        response = self.client.post(f"/v1/models/{self.model}/predict", json={"input": row})
        data = response.json()
        if response.status_code == 503 and data.get("code") == "backend_busy":
            return "busy"
        backend = "pytorch" if "torch" in self.model else "onnx"
        if (
            response.status_code != 200
            or data.get("output") != expected
            or data["execution"]["version"] != "1"
            or data["execution"]["backend"] != backend
            or data["execution"]["model"] != self.model
            or data["request_id"] != response.headers.get("X-Request-ID")
        ):
            raise ValueError(f"Invalid prediction for {self.model}: HTTP {response.status_code}")
        if self.model == "classifier-cached" and response.headers.get("X-Cache") == "HIT":
            return "hit"
        return "ok"

    def counters(self):
        lines = self.client.get("/metrics").text.splitlines()
        return {
            key: float(value)
            for line in lines
            if line.startswith("gateway_")
            for key, value in [line.split()]
        }


def traffic(users, rate, seconds, offset):
    """Allow 1 ms of timer jitter at 1,000 RPS. Never replay a longer backlog."""
    pool = Pool(Predictor.concurrency)
    start = perf_counter()
    samples = []
    submitted = full = peak = late = 0

    def send(index):
        nonlocal late
        # The hit-only profile cycles through four primed keys.
        user = users[(index // 2 + index // 8) % len(users)]
        if user.model == "classifier-cached":
            value = index % 4
        else:
            value = offset + index if index % 2 else (index // 2) % 4
        sent = perf_counter()
        if sent - start >= seconds:
            late += 1
            return
        outcome = user.predict(value)
        samples.append([round(sent - start, 6), round((perf_counter() - sent) * 1000, 4), outcome])

    slot = 0
    while slot < rate * seconds:
        delay = start + slot / rate - perf_counter()
        if delay > 0:
            sleep(delay)
        elapsed = perf_counter() - start
        if elapsed >= seconds:
            break
        slot = max(slot, int(elapsed * rate) - rate // 1000)
        if pool.full():
            full += 1
        else:
            pool.spawn(send, submitted)
            submitted += 1
            peak = max(peak, len(pool))
        slot += 1
    pool.join()
    if len(samples) + late != submitted:
        raise RuntimeError("A Locust request failed validation or transport")
    return samples, max(seconds, perf_counter() - start), full, peak


def measure(users, rate, seconds, offset):
    for user in users:
        for value in range(4):
            if user.predict(value) == "busy":
                raise RuntimeError("Warmup failed")

    def snapshot():
        totals = Counter()
        counts = []
        for user in users:
            values = user.counters()
            totals.update(values)
            counts.append(int(values["gateway_prediction_duration_seconds_count"]))
        return totals, counts

    traffic(users, rate, 2, offset)
    before, start = snapshot()
    samples, duration, full, peak = traffic(users, rate, seconds, offset + 2 * rate)
    after, end = snapshot()
    requests = [b - a for a, b in zip(start, end, strict=True)]

    def delta(key):
        return int(after[key] - before[key])

    times = sorted(ms for _, ms, outcome in samples if outcome != "busy")
    hits = sorted(ms for _, ms, outcome in samples if outcome == "hit")
    busy = len(samples) - len(times)
    runs = delta("gateway_batch_size_rows_count")
    cache = {
        k: delta(f'gateway_cache_rows_total{{outcome="{k}"}}') for k in ("hit", "miss", "bypass")
    }
    timeouts = delta('gateway_cache_read_failures_total{outcome="timeout"}')
    errors = delta('gateway_cache_read_failures_total{outcome="error"}')
    if timeouts + errors != cache["bypass"]:
        raise RuntimeError("Unexplained cache bypass on a single-row request")
    if not times or min(requests) <= 0 or sum(requests) != len(samples):
        raise RuntimeError("Missing successes or mismatched gateway and client request counts")
    model = users[0].model
    cached = model.endswith("-cached")
    if model == "classifier-cached" and len(hits) != cache["hit"]:
        raise RuntimeError("Confirmed cache hits disagree with gateway counters")
    if sum(cache.values()) != (len(samples) if cached else 0) or (cached and not cache["hit"]):
        raise RuntimeError("Cache configuration or counters do not match the workload")
    if delta("gateway_batch_size_rows_sum") + cache["hit"] != len(times):
        raise RuntimeError("Executed rows plus hits must match valid responses")
    return {
        "model": model,
        "target": rate,
        "sent_rps": round(len(samples) / seconds, 2),
        "ok_rps": round(len(times) / duration, 2),
        "skipped": rate * seconds - len(samples),
        "pool_full": full,
        "scheduler_missed": rate * seconds - len(samples) - full,
        "peak_inflight": peak,
        "ok": len(times),
        "busy": busy,
        "hit_p95_ms": hits[ceil(0.95 * len(hits)) - 1] if hits else "",
        "error_pct": round(100 * busy / len(samples), 2),
        **{f"p{p}_ms": times[ceil(p * len(times) / 100) - 1] for p in (50, 95, 99)},
        "runs": runs,
        "rows_per_run": round(delta("gateway_batch_size_rows_sum") / runs, 3) if runs else 0,
        **cache,
        "cache_timeouts": timeouts,
        "cache_errors": errors,
        "workers": len(users),
        "worker_requests": requests,
        **{
            op + "_calls": delta(f'gateway_io_calls_total{{operation="{op}"}}')
            for op in ("registry", "cache_read", "cache_write")
        },
        "cpu_s": round(
            after["gateway_process_cpu_seconds_total"]
            - before["gateway_process_cpu_seconds_total"],
            6,
        ),
        "rss_mib": round(after["gateway_process_resident_bytes"] / 2**20, 2),
        "peak_rss_mib": round(after["gateway_process_peak_resident_bytes"] / 2**20, 2),
        "elapsed_s": round(duration, 5),
        "samples": samples,
    }


if __name__ == "__main__":
    seconds = int(sys.argv[1])
    users = []
    for host in sys.argv[3:] or ["gateway"]:
        Predictor.host = f"http://{host}:8000"
        users.append(Predictor(Environment()))
    for rate, model in json.loads(sys.argv[2]):
        for user in users:
            user.model = model
        case = measure(users, rate, seconds, rate * 1000)
        print(json.dumps(case))
        print(
            model,
            rate,
            case["sent_rps"],
            case["ok_rps"],
            case["p95_ms"],
            case["busy"],
            file=sys.stderr,
        )
