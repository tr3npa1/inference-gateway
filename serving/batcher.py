"""Combine compatible rows for one loaded tensor backend on its owning event loop."""

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from contextvars import Context
from dataclasses import dataclass, field

from monitoring.tracing import Submission, batch_trace


class BackendBusy(Exception):
    """The deployment has no available execution slot."""


class BackendFailure(Exception):
    """The runtime failed to produce a valid output."""


@dataclass(slots=True)
class _Group:
    items: dict = field(default_factory=dict)
    waiters: int = 0
    task: asyncio.Task = field(init=False)


async def coalesce(pending: dict, key, run, items=None, limit=64):
    """Share one I/O operation among callers ready in the same event-loop turn."""
    group = pending.get(key)
    if group is None or (items and len(group.items) + len(items) > limit):
        group = pending[key] = _Group(items or {})

        async def dispatch():
            # Close the group BEFORE reading. Later arrivals require a fresh snapshot.
            if pending.get(key) is group:
                del pending[key]
            return await run(group.items)

        group.task = asyncio.create_task(dispatch(), context=Context())
    elif items:
        group.items.update(items)
    group.waiters += 1
    try:
        return await asyncio.shield(group.task)
    finally:
        group.waiters -= 1
        if not group.waiters and not group.task.done():
            if pending.get(key) is group:
                del pending[key]
            group.task.cancel()


@dataclass(slots=True)
class _Row:
    values: list[float]
    tenant: str | None
    flush_at: float
    deadline: float
    reply: asyncio.Future[list[float]]
    submission: Submission


class DynamicBatcher:
    def __init__(
        self,
        run: Callable[[Sequence[list[float]]], Awaitable[list[list[float]]]],
        max_size: int,
        window_ms: float,
        *,
        queue_batches: int | None = None,
    ):
        queue_batches = 2 if queue_batches is None else queue_batches
        if max_size < 1 or queue_batches < 1:
            raise ValueError("Batch size and queue capacity must be positive")
        self._run = run
        self._max_size = max_size
        self._capacity = max_size * queue_batches
        self._window = window_ms / 1000
        self._waiting: deque[_Row] = deque()
        self._changed = asyncio.Event()
        self._worker: asyncio.Task[None] | None = None
        self._closed = False

    def _discard_finished(self, now: float) -> None:
        for row in self._waiting:
            if not row.reply.done() and row.deadline <= now:
                row.reply.set_exception(TimeoutError())
        self._waiting = deque(row for row in self._waiting if not row.reply.done())

    def _next_batch(self, now: float) -> list[_Row]:
        batch = []
        stale = False
        for row in self._waiting:
            if row.reply.done() or row.deadline <= now:
                stale = True
                continue
            if batch and (
                row.tenant != batch[0].tenant
                or (not self._window and row.submission is not batch[0].submission)
            ):
                break
            batch.append(row)
            if len(batch) == self._max_size:
                break
        if stale:
            self._discard_finished(now)
        return batch

    async def submit(
        self, items: Sequence[list[float]], deadline: float, *, tenant: str | None = None
    ) -> list[list[float]]:
        loop = asyncio.get_running_loop()
        now = loop.time()
        if now >= deadline:
            raise TimeoutError
        if not 1 <= len(items) <= self._max_size:
            raise ValueError("Batch exceeds deployment capacity")
        if self._closed:
            raise BackendBusy
        if len(self._waiting) + len(items) > self._capacity:
            self._discard_finished(now)
            if len(self._waiting) + len(items) > self._capacity:
                raise BackendBusy
        submission = Submission()
        rows = [
            _Row(item, tenant, now + self._window, deadline, loop.create_future(), submission)
            for item in items
        ]
        self._waiting.extend(rows)
        self._changed.set()
        if self._worker is None:
            self._worker = asyncio.create_task(self._dispatch(), context=Context())
        try:
            async with asyncio.timeout_at(deadline):
                if len(rows) == 1:
                    outputs = [await rows[0].reply]
                else:
                    outputs = await asyncio.gather(*(row.reply for row in rows))
                if loop.time() >= deadline:
                    raise TimeoutError
                return outputs
        except BaseException:
            # A departing caller may have left other rows waiting behind it.
            for row in rows:
                row.reply.cancel()
            self._changed.set()
            raise

    async def _dispatch(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            while self._waiting:
                now = loop.time()
                batch = self._next_batch(now)
                if not batch:
                    break
                flush_at = batch[0].flush_at
                earliest = min(row.deadline for row in batch)
                # Wait only at the tail. A tenant boundary already seals a partial batch.
                if len(batch) == len(self._waiting) < self._max_size and now < flush_at < earliest:
                    self._changed.clear()
                    try:
                        async with asyncio.timeout_at(flush_at):
                            await self._changed.wait()
                    except TimeoutError:
                        pass
                    continue
                for _ in batch:
                    self._waiting.popleft()
                try:
                    with batch_trace({row.submission for row in batch}):
                        outputs = await self._run([row.values for row in batch])
                        if len(outputs) != len(batch):
                            raise BackendFailure("Unexpected batch output count")
                except Exception as exc:
                    for row in batch:
                        if not row.reply.done():
                            row.reply.set_exception(exc)
                else:
                    for row, output in zip(batch, outputs, strict=True):
                        if not row.reply.done():
                            row.reply.set_result(output)
        finally:
            self._worker = None

    def reject_waiting(self, error: Exception) -> None:
        for row in self._waiting:
            if not row.reply.done():
                row.reply.set_exception(error)
        self._waiting.clear()
        self._changed.set()

    def stop_accepting(self) -> None:
        self._closed = True
        self.reject_waiting(BackendBusy())

    async def aclose(self) -> None:
        self.stop_accepting()
        if self._worker is not None:
            await asyncio.shield(self._worker)
