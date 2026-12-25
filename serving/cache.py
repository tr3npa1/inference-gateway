"""Optional Redis reuse for deterministic, independent tensor rows."""

import asyncio
import hashlib
import json
import logging
from collections.abc import Awaitable, Callable
from math import prod

from redis.asyncio import Redis

from monitoring.metrics import Metrics
from monitoring.tracing import step
from serving.tensor import Rows, TensorBackend


class PredictionCache:
    def __init__(self, client: Redis, namespace: str):
        self.client = client
        self.namespace = namespace

    async def _attempt(self, operation, deadline: float):
        # A slow cache must leave time for inference and response construction.
        budget = min(0.05, (deadline - asyncio.get_running_loop().time()) / 10)
        if budget <= 0:
            raise TimeoutError
        try:
            async with asyncio.timeout(budget):
                return await operation()
        except Exception as exc:
            # Only Redis I/O runs here. Cancellation still propagates to the route.
            logging.getLogger(__name__).warning("Cache bypassed (%s)", type(exc).__name__)
            return None

    async def predict(
        self,
        tenant: str | None,
        model: str,
        backend: TensorBackend,
        rows: Rows,
        deadline: float,
        compute: Callable[[Rows], Awaitable[Rows]],
        metrics: Metrics,
    ) -> tuple[Rows, str]:
        import numpy as np

        scope = json.dumps([self.namespace, tenant, model, backend.cache_identity]).encode()
        keys = [
            "ig:v2:" + hashlib.sha256(scope + np.asarray(row, dtype="<f4").tobytes()).hexdigest()
            for row in rows
        ]
        unique = dict(zip(keys, rows, strict=True))
        with step("cache_read", rows=len(unique)) as lookup:
            answers = await self._read(list(unique), prod(backend.spec.output_shape), deadline)
            lookup["hits"] = len(answers) if answers is not None else 0
        if answers is None:
            metrics.cache_rows["bypass"] += len(rows)
            return await compute(rows), "BYPASS"

        hits = sum(key in answers for key in keys)
        metrics.cache_rows["hit"] += hits
        metrics.cache_rows["miss"] += len(rows) - hits
        missing = [key for key in unique if key not in answers]
        status = "HIT"
        if missing:
            status = "PARTIAL" if answers else "MISS"
            outputs = await compute([unique[key] for key in missing])
            fresh = dict(zip(missing, outputs, strict=True))
            with step("cache_write", rows=len(fresh)):
                await self._write(fresh, backend.spec.cache_ttl_seconds, deadline)
            answers.update(fresh)
        return [answers[key] for key in keys], status

    async def _read(
        self, keys: list[str], width: int, deadline: float
    ) -> dict[str, list[float]] | None:
        import numpy as np

        values = await self._attempt(lambda: self.client.mget(keys), deadline)
        if values is None:
            return None
        answers = {}
        for key, value in zip(keys, values, strict=True):
            if not isinstance(value, bytes) or len(value) != width * 4 + 32:
                continue
            digest, data = value[:32], value[32:]
            if digest == hashlib.sha256(key.encode() + data).digest():
                output = np.frombuffer(data, dtype="<f4")
                if np.isfinite(output).all():
                    answers[key] = output.tolist()
        return answers

    async def _write(self, fresh: dict[str, list[float]], ttl: int, deadline: float) -> None:
        import numpy as np

        pipe = self.client.pipeline(transaction=False)
        for key, output in fresh.items():
            data = np.asarray(output, dtype="<f4").tobytes()
            digest = hashlib.sha256(key.encode() + data).digest()
            pipe.set(key, digest + data, ex=ttl)
        await self._attempt(pipe.execute, deadline)
