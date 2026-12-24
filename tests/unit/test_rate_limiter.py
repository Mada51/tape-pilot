"""Unit tests for PriorityTokenBucketLimiter."""

from __future__ import annotations

import asyncio

import pytest

from tape_pilot.kiwoom.rate_limiter import PriorityTokenBucketLimiter, RequestPriority


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, duration: float) -> None:
        self.sleeps.append(duration)
        self.now += duration
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_token_bucket_enforces_burst_and_refill_rate() -> None:
    fake = _FakeClock()
    limiter = PriorityTokenBucketLimiter(
        rate_per_sec=2.0,
        capacity=2,
        clock=fake.clock,
        sleep=fake.sleep,
    )

    # First 2 tokens consumed immediately from burst capacity
    await limiter.acquire()
    await limiter.acquire()
    assert fake.now == pytest.approx(0.0)

    # Next 3 tokens must wait 0.5s each (rate=2/sec)
    await limiter.acquire()
    await limiter.acquire()
    await limiter.acquire()
    assert fake.now == pytest.approx(1.5)
    assert len(fake.sleeps) == 3
    await limiter.close()


@pytest.mark.asyncio
async def test_high_priority_preempts_low_and_normal_waiters() -> None:
    fake = _FakeClock()
    gate = asyncio.Event()

    async def gated_sleep(duration: float) -> None:
        await gate.wait()
        fake.now += duration
        await asyncio.sleep(0)

    limiter = PriorityTokenBucketLimiter(
        rate_per_sec=2.0,
        capacity=1,
        clock=fake.clock,
        sleep=gated_sleep,
    )

    # Exhaust initial burst token
    await limiter.acquire(RequestPriority.NORMAL)

    order: list[str] = []

    async def worker(label: str, prio: RequestPriority) -> None:
        await limiter.acquire(prio)
        order.append(label)

    t_low = asyncio.create_task(worker("low-1", RequestPriority.LOW))
    t_norm = asyncio.create_task(worker("norm-1", RequestPriority.NORMAL))
    t_high1 = asyncio.create_task(worker("high-1", RequestPriority.HIGH))
    t_high2 = asyncio.create_task(worker("high-2", RequestPriority.HIGH))

    # Yield so all 4 coroutines enqueue into the priority heap before draining resumes
    await asyncio.sleep(0)
    gate.set()

    await asyncio.gather(t_low, t_norm, t_high1, t_high2)
    assert order == ["high-1", "high-2", "norm-1", "low-1"]
    await limiter.close()


@pytest.mark.asyncio
async def test_cancelled_waiter_does_not_block_subsequent_waiters() -> None:
    fake = _FakeClock()
    gate = asyncio.Event()

    async def gated_sleep(duration: float) -> None:
        await gate.wait()
        fake.now += duration
        await asyncio.sleep(0)

    limiter = PriorityTokenBucketLimiter(
        rate_per_sec=2.0,
        capacity=1,
        clock=fake.clock,
        sleep=gated_sleep,
    )
    await limiter.acquire()

    t_cancel = asyncio.create_task(limiter.acquire(RequestPriority.HIGH))
    t_survivor = asyncio.create_task(limiter.acquire(RequestPriority.LOW))
    await asyncio.sleep(0)

    t_cancel.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t_cancel

    gate.set()
    await t_survivor
    assert fake.now == pytest.approx(0.5)
    await limiter.close()
