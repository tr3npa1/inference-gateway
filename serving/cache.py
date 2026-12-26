"""Optional Redis reuse for deterministic, independent tensor rows."""

import asyncio
import hashlib
import json
import logging
from collections.abc import Awaitable, Callable
from math import prod

from redis.asyncio import Redis
from redis.exceptions import TimeoutError as RedisTimeout

from monitoring.metrics import Metrics
from monitoring.tracing import step
from serving.batcher import coalesce
from serving.tensor import MAX_ITEMS, MAX_VALUES, Rows, TensorBackend


class PredictionCache:
    def __init__(self, client: Redis, namespace: str):
        self.client = client
        self.namespace = namespace
        self.pending = {}

    async def _attempt(self, operation, deadline: float, *, reads: Metrics | None = None):
        # A slow cache must leave time for inference and response construction.
        budget = min(0.05, (deadline - asyncio.get_running_loop().time()) / 10)
        if budget <= 0:
            raise TimeoutError
        try:
            async with asyncio.timeout(budget):
                return await operation()
        except Exception as exc:
            # Only Redis I/O runs here. Cancellation still propagates to the route.
            if reads is not None:
                reason = "timeout" if isinstance(exc, (TimeoutError, RedisTimeout)) else "error"
                reads.cache_read_failures[reason] += 1
            else:
                logging.getLogger(__name__).warning("Cache write failed (%s)", type(exc).__name__)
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
        width = prod(backend.spec.output_shape)
        limit = min(MAX_ITEMS, MAX_VALUES // width)
        with step("cache_read", rows=len(unique)) as lookup:
            answers = await self._read(scope, list(unique), width, limit, deadline, metrics)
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
                await self._write(
                    scope, fresh, backend.spec.cache_ttl_seconds, limit, deadline, metrics
                )
            answers.update(fresh)
        return [answers[key] for key in keys], status

    async def _read(
        self, scope, keys: list[str], width: int, limit: int, deadline: float, metrics: Metrics
    ) -> dict[str, list[float]] | None:
        import numpy as np

        async def fetch(group):
            metrics.io_calls["cache_read"] += 1
            values = await self.client.mget(list(group))
            return dict(zip(group, values, strict=True))

        values = await self._attempt(
            lambda: coalesce(self.pending, (scope, "read"), fetch, dict.fromkeys(keys), limit),
            deadline,
            reads=metrics,
        )
        if values is None:
            return None
        answers = {}
        for key in keys:
            value = values[key]
            if not isinstance(value, bytes) or len(value) != width * 4 + 32:
                continue
            digest, data = value[:32], value[32:]
            if digest == hashlib.sha256(key.encode() + data).digest():
                output = np.frombuffer(data, dtype="<f4")
                if np.isfinite(output).all():
                    answers[key] = output.tolist()
        return answers

    async def _write(
        self, scope, fresh, ttl: int, limit: int, deadline: float, metrics: Metrics
    ) -> None:
        import numpy as np

        async def publish(group):
            metrics.io_calls["cache_write"] += 1
            if len(group) == 1:
                key, value = next(iter(group.items()))
                return await self.client.set(key, value, ex=ttl)
            pipe = self.client.pipeline(transaction=False)
            for key, value in group.items():
                pipe.set(key, value, ex=ttl)
            await pipe.execute()

        encoded = {}
        for key, output in fresh.items():
            data = np.asarray(output, dtype="<f4").tobytes()
            digest = hashlib.sha256(key.encode() + data).digest()
            encoded[key] = digest + data
        await self._attempt(
            lambda: coalesce(self.pending, (scope, "write", ttl), publish, encoded, limit), deadline
        )
