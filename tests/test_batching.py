import asyncio

import pytest

from inference_gateway.batching import DynamicBatcher
from inference_gateway.serving import BackendBusy, BackendFailure


def test_partial_batch_flushes_on_window_or_urgent_deadline() -> None:
    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        calls = []

        async def run(rows):
            calls.append(loop.time())
            return list(rows)

        partial = DynamicBatcher(run, 4, 10)
        start = loop.time()
        assert await partial.submit([[1.0]], start + 5) == [[1.0]]
        assert calls[0] >= start + 0.010
        urgent = DynamicBatcher(run, 4, 60_000)
        async with asyncio.timeout(2):
            assert await urgent.submit([[2.0]], loop.time() + 10) == [[2.0]]

    asyncio.run(exercise())


def test_fifo_capacity_and_cancelled_queued_row() -> None:
    async def exercise() -> None:
        started, release = asyncio.Event(), asyncio.Event()
        batches = []

        async def run(rows):
            batches.append(list(rows))
            started.set()
            await release.wait()
            return list(rows)

        batcher = DynamicBatcher(run, 2, 30_000)
        deadline = asyncio.get_running_loop().time() + 60
        async with asyncio.timeout(5):
            first = asyncio.create_task(batcher.submit([[0.0], [1.0]], deadline))
            await started.wait()
            dropped = asyncio.create_task(batcher.submit([[-1.0]], deadline))
            queued = [
                asyncio.create_task(batcher.submit([[float(i)]], deadline)) for i in (2, 3, 4)
            ]
            await asyncio.sleep(0)
            dropped.cancel()
            with pytest.raises(asyncio.CancelledError):
                await dropped
            # One space is free. Neither row of this two-row chunk may be admitted.
            with pytest.raises(BackendBusy):
                await batcher.submit([[98.0], [99.0]], deadline)
            queued.append(asyncio.create_task(batcher.submit([[5.0]], deadline)))
            release.set()
            assert await first == [[0.0], [1.0]]
            assert await asyncio.gather(*queued) == [[[2.0]], [[3.0]], [[4.0]], [[5.0]]]
        assert batches == [[[0.0], [1.0]], [[2.0], [3.0]], [[4.0], [5.0]]]

    asyncio.run(exercise())


def test_expired_caller_does_not_cancel_shared_execution() -> None:
    async def exercise() -> None:
        started, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def run(rows):
            calls.append(list(rows))
            started.set()
            await release.wait()
            return list(rows)

        batcher = DynamicBatcher(run, 2, 3)
        now = asyncio.get_running_loop().time
        async with asyncio.timeout(5):
            short = asyncio.create_task(batcher.submit([[1.0]], now() + 0.25))
            survivor = asyncio.create_task(batcher.submit([[2.0]], now() + 10))
            await started.wait()
            with pytest.raises(TimeoutError):
                await short
            assert not survivor.done()
            waiting = asyncio.create_task(batcher.submit([[3.0]], now() + 10))
            await asyncio.sleep(0)
            closing = asyncio.create_task(batcher.aclose())
            with pytest.raises(BackendBusy):
                await waiting
            assert not closing.done()
            release.set()
            assert await survivor == [[2.0]]
            await closing
        assert calls == [[[1.0], [2.0]]]

    asyncio.run(exercise())


def test_failed_execution_reaches_all_callers_and_next_batch_can_run() -> None:
    async def exercise() -> None:
        async def run(rows):
            if rows[0][0] < 0:
                raise BackendFailure("test execution failure")
            return list(rows)

        batcher = DynamicBatcher(run, 2, 5)
        deadline = asyncio.get_running_loop().time() + 5
        errors = await asyncio.gather(
            batcher.submit([[-1.0]], deadline),
            batcher.submit([[1.0]], deadline),
            return_exceptions=True,
        )
        assert all(isinstance(error, BackendFailure) for error in errors)
        assert await batcher.submit([[2.0]], deadline) == [[2.0]]

    asyncio.run(exercise())


@pytest.mark.parametrize("size,window_ms", [(1, 0), (4, 0), (4, 60_000)])
def test_burst_respects_queue_capacity_and_execution_order(size: int, window_ms: int) -> None:
    async def exercise() -> None:
        started, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def run(rows):
            calls.append(list(rows))
            started.set()
            await release.wait()
            return list(rows)

        queue = DynamicBatcher(run, size, window_ms, queue_batches=3)
        deadline = asyncio.get_running_loop().time() + 120
        async with asyncio.timeout(5):
            first = asyncio.create_task(queue.submit([[0.0]] * size, deadline))
            await started.wait()
            try:
                rows = [[float(i)] for i in range(1, 33)]
                tasks = [asyncio.create_task(queue.submit([row], deadline)) for row in rows]
                await asyncio.sleep(0)
                capacity = 3 * size
                with pytest.raises(BackendBusy):
                    await queue.submit([[99.0]], deadline)
                assert len(calls) == 1
            finally:
                release.set()
            await first
            results = await asyncio.gather(*tasks, return_exceptions=True)
            assert results[:capacity] == [[row] for row in rows[:capacity]]
            assert all(isinstance(error, BackendBusy) for error in results[capacity:])
            step = size if window_ms else 1
            assert calls[1:] == [rows[i : i + step] for i in range(0, capacity, step)]
            await queue.aclose()

    asyncio.run(exercise())
