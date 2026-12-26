"""Prometheus text metrics owned by one gateway event loop."""

from bisect import bisect_left
from collections import Counter
from itertools import accumulate
from pathlib import Path
from time import process_time

SECONDS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)


class Histogram:
    def __init__(self, bounds=SECONDS):
        self.bounds = bounds
        self.counts = [0] * (len(bounds) + 1)
        self.total = 0

    def observe(self, value):
        self.counts[bisect_left(self.bounds, value)] += 1
        self.total += value

    def lines(self, name, description):
        yield f"# HELP {name} {description}"
        yield f"# TYPE {name} histogram"
        for limit, count in zip((*self.bounds, "+Inf"), accumulate(self.counts), strict=True):
            yield f'{name}_bucket{{le="{limit}"}} {count}'
        yield f"{name}_count {sum(self.counts)}"
        yield f"{name}_sum {self.total}"


class Metrics:
    def __init__(self):
        self.requests = Counter()
        self.executions = Counter()
        self.cache_rows = Counter(hit=0, miss=0, bypass=0)
        self.cache_read_failures = Counter(timeout=0, error=0)
        self.io_calls = Counter(registry=0, cache_read=0, cache_write=0)
        self.canary = Counter(success=0, failure=0)
        self.fallbacks = 0
        self.request_time = Histogram()
        self.execution_time = Histogram()
        self.batch_size = Histogram((1, 2, 4, 8, 16, 32, 64))

    def render(self) -> str:
        # Only server-defined labels. Never include a URL, model name, tenant or request ID.
        lines = [
            "# HELP gateway_process_cpu_seconds_total CPU time consumed by this worker.",
            "# TYPE gateway_process_cpu_seconds_total counter",
            f"gateway_process_cpu_seconds_total {process_time()}",
            "# HELP gateway_prediction_requests_total Requests by operation and status.",
            "# TYPE gateway_prediction_requests_total counter",
            *(
                f'gateway_prediction_requests_total{{operation="{op}",status="{status}"}} {n}'
                for (op, status), n in sorted(self.requests.items())
            ),
            "# HELP gateway_executions_total Physical model runs by backend and outcome.",
            "# TYPE gateway_executions_total counter",
            *(
                f'gateway_executions_total{{backend="{kind}",outcome="{result}"}} {n}'
                for (kind, result), n in sorted(self.executions.items())
            ),
            "# HELP gateway_fallbacks_total Predictions produced by the spare.",
            "# TYPE gateway_fallbacks_total counter",
            f"gateway_fallbacks_total {self.fallbacks}",
        ]
        # Linux exposes both current and high-water resident memory in KiB.
        try:
            status = Path("/proc/self/status").read_bytes().splitlines()
        except OSError:
            status = ()
        for line in status:
            if line.startswith((b"VmRSS:", b"VmHWM:")):
                key = "resident" if line.startswith(b"VmRSS:") else "peak_resident"
                name = f"gateway_process_{key}_bytes"
                lines.extend((f"# TYPE {name} gauge", f"{name} {int(line.split()[1]) * 1024}"))
        lines.extend(
            (
                "# HELP gateway_io_calls_total Physical prediction lookups and cache operations.",
                "# TYPE gateway_io_calls_total counter",
                *(
                    f'gateway_io_calls_total{{operation="{op}"}} {n}'
                    for op, n in self.io_calls.items()
                ),
            )
        )
        for name, counts, help_text in (
            (
                "cache_read_failures",
                self.cache_read_failures,
                "Logical cache reads that failed by cause.",
            ),
            ("cache_rows", self.cache_rows, "Valid row lookups before deduplication."),
            ("canary_attempts", self.canary, "Fresh candidate outcomes before fallback."),
        ):
            lines.append(f"# HELP gateway_{name}_total {help_text}")
            lines.append(f"# TYPE gateway_{name}_total counter")
            for result, count in counts.items():
                lines.append(f'gateway_{name}_total{{outcome="{result}"}} {count}')
        for name, histogram, help_text in (
            (
                "prediction_duration_seconds",
                self.request_time,
                "Time to prediction response headers.",
            ),
            (
                "execution_duration_seconds",
                self.execution_time,
                "Time to model outcome or timeout.",
            ),
            ("batch_size_rows", self.batch_size, "Input rows per physical model run."),
        ):
            lines.extend(histogram.lines(f"gateway_{name}", help_text))
        return "\n".join(lines) + "\n"
