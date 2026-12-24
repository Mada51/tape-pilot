"""Async priority-aware Token Bucket rate limiter for Kiwoom REST API."""

from __future__ import annotations

import asyncio
import heapq
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from enum import IntEnum


class RequestPriority(IntEnum):
    """Scheduling priority when REST rate limit tokens are contended."""

    HIGH = 0  # Emergency stop-loss, orders, cancellations
    NORMAL = 1  # Balance / orderable cash inquiries
    LOW = 2  # Screener ranking polls


class PriorityTokenBucketLimiter:
    """Async Token Bucket with strict priority queue and cancellation safety."""

    def __init__(
        self,
        *,
        rate_per_sec: float,
        capacity: int = 1,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if rate_per_sec <= 0:
            raise ValueError("rate_per_sec must be > 0")
        if capacity < 1:
            raise ValueError("capacity must be >= 1")

        self._rate = float(rate_per_sec)
        self._capacity = float(capacity)
        self._tokens = float(capacity)
        self._clock = clock
        self._sleep = sleep
        self._last_refill = clock()
        self._seq = 0
        self._waiters: list[tuple[int, int, asyncio.Future[None]]] = []
        self._drain_task: asyncio.Task[None] | None = None

    @property
    def rate_per_sec(self) -> float:
        return self._rate

    @property
    def capacity(self) -> float:
        return self._capacity

    def _refill(self) -> None:
        now = self._clock()
        elapsed = max(0.0, now - self._last_refill)
        if elapsed > 0.0:
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
            self._last_refill = now

    async def acquire(self, priority: RequestPriority = RequestPriority.NORMAL) -> None:
        """Wait until one rate-limit token is granted according to request priority."""
        self._refill()
        if not self._waiters and self._tokens >= 1.0:
            self._tokens -= 1.0
            return

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        self._seq += 1
        heapq.heappush(self._waiters, (int(priority), self._seq, fut))

        if self._drain_task is None or self._drain_task.done():
            self._drain_task = loop.create_task(self._drain())

        try:
            await fut
        except asyncio.CancelledError:
            # If the drain task granted a token right before cancellation propagated, return it.
            if fut.done() and not fut.cancelled():
                self._tokens = min(self._capacity, self._tokens + 1.0)
            raise

    async def _drain(self) -> None:
        try:
            while self._waiters:
                while self._waiters and self._waiters[0][2].done():
                    heapq.heappop(self._waiters)
                if not self._waiters:
                    break

                self._refill()
                if self._tokens >= 1.0:
                    _, _, fut = heapq.heappop(self._waiters)
                    if not fut.done():
                        self._tokens -= 1.0
                        fut.set_result(None)
                    continue

                wait_seconds = (1.0 - self._tokens) / self._rate
                await self._sleep(wait_seconds)
        finally:
            self._drain_task = None

    async def close(self) -> None:
        """Cancel background drain task and pending waiters on shutdown."""
        if self._drain_task is not None and not self._drain_task.done():
            self._drain_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._drain_task
        while self._waiters:
            _, _, fut = heapq.heappop(self._waiters)
            if not fut.done():
                fut.cancel()
