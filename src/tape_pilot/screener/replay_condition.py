"""Offline replay simulator for fake condition search SNAPSHOT / INSERT(I) / DELETE(D) events."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from tape_pilot.models.market import ConditionAction, ConditionEvent
from tape_pilot.models.symbol import normalize_symbol


class ReplayConditionSimulator:
    """Emits scripted or JSONL condition search events for offline replay and testing."""

    def __init__(
        self,
        events: Iterable[ConditionEvent],
        *,
        speed: float = 0.0,
    ) -> None:
        self._events = sorted(events, key=lambda e: e.timestamp)
        self._speed = max(0.0, speed)

    @property
    def events(self) -> list[ConditionEvent]:
        return list(self._events)

    @classmethod
    def from_jsonl(cls, path: Path | str, *, speed: float = 0.0) -> ReplayConditionSimulator:
        """Load scripted condition events from a `.jsonl` or `.jsonl.gz` file."""
        from tape_pilot.market_data.recorder import open_jsonl_text

        loaded: list[ConditionEvent] = []
        with open_jsonl_text(path) as fp:
            for line in fp:
                stripped = line.strip()
                if not stripped:
                    continue
                raw = json.loads(stripped)
                action_raw = str(raw.get("action", "I")).strip().upper()
                action = (
                    ConditionAction.SNAPSHOT
                    if action_raw == "SNAPSHOT"
                    else ConditionAction.DELETE
                    if action_raw == "D"
                    else ConditionAction.INSERT
                )
                ts_raw = raw.get("timestamp") or raw.get("ts")
                ts = datetime.fromisoformat(ts_raw) if isinstance(ts_raw, str) else datetime.now(UTC)
                loaded.append(
                    ConditionEvent(
                        symbol=normalize_symbol(str(raw["symbol"])),
                        condition_name=str(raw.get("condition_name", "TAPE_EARLY_BREAK")),
                        seq=str(raw.get("seq", "0")),
                        action=action,
                        is_initial=bool(raw.get("is_initial", action == ConditionAction.SNAPSHOT)),
                        timestamp=ts,
                    )
                )
        return cls(loaded, speed=speed)

    async def replay(
        self,
        handler: Callable[[ConditionEvent], Awaitable[None]],
    ) -> int:
        """Dispatch all scripted condition events sequentially into an async handler."""
        prev_ts: datetime | None = None
        count = 0
        for event in self._events:
            if self._speed > 0.0 and prev_ts is not None:
                delta = (event.timestamp - prev_ts).total_seconds()
                if delta > 0:
                    await asyncio.sleep(delta / self._speed)
            await handler(event)
            prev_ts = event.timestamp
            count += 1
        return count


def build_sample_early_break_events(
    *,
    condition_name: str = "TAPE_EARLY_BREAK",
    seq: str = "0",
    base_time: datetime | None = None,
) -> list[ConditionEvent]:
    """Generate a realistic sequence of SNAPSHOT, live INSERT(I), DELETE(D), and reentry(I)."""
    t0 = base_time or datetime(2026, 12, 23, 0, 2, 0, tzinfo=UTC)  # 09:02 KST
    return [
        ConditionEvent(
            symbol="A005930",
            condition_name=condition_name,
            seq=seq,
            action=ConditionAction.SNAPSHOT,
            is_initial=True,
            timestamp=t0,
        ),
        ConditionEvent(
            symbol="A000660",
            condition_name=condition_name,
            seq=seq,
            action=ConditionAction.INSERT,
            is_initial=False,
            timestamp=t0 + timedelta(seconds=15),
        ),
        ConditionEvent(
            symbol="A000660",
            condition_name=condition_name,
            seq=seq,
            action=ConditionAction.DELETE,
            is_initial=False,
            timestamp=t0 + timedelta(seconds=45),
        ),
        ConditionEvent(
            symbol="A000660",
            condition_name=condition_name,
            seq=seq,
            action=ConditionAction.INSERT,
            is_initial=False,
            timestamp=t0 + timedelta(seconds=90),
        ),
    ]
