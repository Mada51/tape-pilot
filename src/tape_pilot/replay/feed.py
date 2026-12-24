"""Offline JSONL ReplayFeed streaming mixed 02 (condition), 0B (trade), and 0D (orderbook) events."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any

from tape_pilot.kiwoom.schemas import (
    WS_TR_CONDITION,
    WS_TR_ORDERBOOK,
    WS_TR_TRADE,
    parse_ws_orderbook,
    parse_ws_trade_tick,
)
from tape_pilot.models.market import (
    ConditionAction,
    ConditionEvent,
    MarketRegimeSnapshot,
    OrderbookSnapshot,
    ProgramSupplySnapshot,
    TradeTick,
)
from tape_pilot.models.symbol import normalize_symbol

REPLAY_EVENT_REGIME = "REGIME"
REPLAY_EVENT_SUPPLY = "SUPPLY"
_KST = timezone(timedelta(hours=9))
REGULAR_MARKET_START_KST = time(9, 0)
REGULAR_MARKET_END_KST = time(15, 30)


def is_regular_market_kst(ts: datetime) -> bool:
    """Return True if timestamp falls within KRX regular trading hours (09:00~15:30 KST)."""
    t = ts.astimezone(_KST).time()
    return REGULAR_MARKET_START_KST <= t <= REGULAR_MARKET_END_KST


@dataclass(slots=True)
class ReplayItem:
    """Single chronological event loaded from a replay JSONL file."""

    kind: str  # "02" | "0B" | "0D" | "REGIME" | "SUPPLY"
    timestamp: datetime
    condition: ConditionEvent | None = None
    trade: TradeTick | None = None
    orderbook: OrderbookSnapshot | None = None
    regime: MarketRegimeSnapshot | None = None
    supply: ProgramSupplySnapshot | None = None


def parse_replay_line(raw_line: str) -> ReplayItem | None:
    """Parse one JSONL record (supporting 0B/0D/02 frames and REGIME/SUPPLY snapshots)."""
    stripped = raw_line.strip()
    if not stripped:
        return None
    obj: dict[str, Any] = json.loads(stripped)
    ts_raw = obj.get("ts") or obj.get("timestamp")
    ts = datetime.fromisoformat(ts_raw) if isinstance(ts_raw, str) else datetime.now(UTC)

    ev_type = str(obj.get("type", "")).strip().upper()
    item = str(obj.get("item") or obj.get("symbol") or "").strip()

    if ev_type in (WS_TR_CONDITION, "CONDITION"):
        action_raw = str(obj.get("action", "I")).strip().upper()
        action = (
            ConditionAction.SNAPSHOT
            if action_raw == "SNAPSHOT"
            else ConditionAction.DELETE
            if action_raw == "D"
            else ConditionAction.INSERT
        )
        cond_name = str(obj.get("condition_name") or "TAPE_EARLY_BREAK").strip()
        seq = str(obj.get("seq", "0")).strip()
        event = ConditionEvent(
            symbol=normalize_symbol(item),
            condition_name=cond_name,
            seq=seq,
            action=action,
            is_initial=bool(obj.get("is_initial", action == ConditionAction.SNAPSHOT)),
            timestamp=ts,
        )
        return ReplayItem(kind=WS_TR_CONDITION, timestamp=ts, condition=event)

    if ev_type == WS_TR_TRADE:
        if isinstance(obj.get("normalized"), dict):
            tick = TradeTick.model_validate(obj["normalized"])
        else:
            values = obj.get("values") if isinstance(obj.get("values"), dict) else {}
            tick = parse_ws_trade_tick(item, values, now=ts)
        if tick is None:
            return None
        return ReplayItem(kind=WS_TR_TRADE, timestamp=tick.timestamp, trade=tick)

    if ev_type == WS_TR_ORDERBOOK:
        if isinstance(obj.get("normalized"), dict):
            ob = OrderbookSnapshot.model_validate(obj["normalized"])
        else:
            values = obj.get("values") if isinstance(obj.get("values"), dict) else {}
            ob = parse_ws_orderbook(item, values, now=ts)
        if ob is None:
            return None
        return ReplayItem(kind=WS_TR_ORDERBOOK, timestamp=ob.timestamp, orderbook=ob)

    if ev_type == REPLAY_EVENT_REGIME:
        payload = (
            obj["normalized"]
            if isinstance(obj.get("normalized"), dict)
            else obj["values"]
            if isinstance(obj.get("values"), dict)
            else obj
        )
        snap_data = dict(payload)
        snap_data.setdefault("updated_at", ts.isoformat())
        regime_snap = MarketRegimeSnapshot.model_validate(snap_data)
        return ReplayItem(
            kind=REPLAY_EVENT_REGIME,
            timestamp=regime_snap.updated_at or ts,
            regime=regime_snap,
        )

    if ev_type == REPLAY_EVENT_SUPPLY:
        payload = (
            obj["normalized"]
            if isinstance(obj.get("normalized"), dict)
            else obj["values"]
            if isinstance(obj.get("values"), dict)
            else obj
        )
        snap_data = dict(payload)
        if not snap_data.get("symbol") and item:
            snap_data["symbol"] = normalize_symbol(item)
        snap_data.setdefault("updated_at", ts.isoformat())
        supply_snap = ProgramSupplySnapshot.model_validate(snap_data)
        return ReplayItem(
            kind=REPLAY_EVENT_SUPPLY,
            timestamp=supply_snap.updated_at or ts,
            supply=supply_snap,
        )

    return None


class ReplayFeed:
    """Chronological async event replayer for offline BOT_MODE=replay execution."""

    def __init__(self, items: list[ReplayItem], *, speed: float = 0.0) -> None:
        self._items = sorted(items, key=lambda x: x.timestamp)
        self._speed = max(0.0, speed)

    @property
    def items(self) -> list[ReplayItem]:
        return list(self._items)

    @classmethod
    def from_jsonl(
        cls,
        path: Path | str,
        *,
        speed: float = 0.0,
        regular_hours_only: bool = False,
    ) -> ReplayFeed:
        """Load events from a plain `.jsonl` or gzipped `.jsonl.gz` replay recording."""
        from tape_pilot.market_data.recorder import open_jsonl_text

        loaded: list[ReplayItem] = []
        with open_jsonl_text(path) as fp:
            for line in fp:
                parsed = parse_replay_line(line)
                if parsed is None:
                    continue
                if regular_hours_only and parsed.kind != WS_TR_CONDITION and not is_regular_market_kst(parsed.timestamp):
                    continue
                loaded.append(parsed)
        return cls(loaded, speed=speed)

    @classmethod
    async def stream_jsonl(
        cls,
        path: Path | str,
        *,
        on_condition: Callable[[ConditionEvent], Awaitable[None]],
        on_orderbook: Callable[[OrderbookSnapshot], Awaitable[None]],
        on_trade: Callable[[TradeTick], Awaitable[None]],
        on_regime: Callable[[MarketRegimeSnapshot], Awaitable[None]] | None = None,
        on_supply: Callable[[ProgramSupplySnapshot], Awaitable[None]] | None = None,
        stop_event: asyncio.Event | None = None,
        regular_hours_only: bool = False,
        progress_callback: Callable[[int], None] | None = None,
        progress_interval: int = 50_000,
    ) -> int:
        """Stream a chronological `.jsonl`/`.jsonl.gz` recording line-by-line in O(1) memory."""
        from tape_pilot.market_data.recorder import open_jsonl_text

        processed = 0
        with open_jsonl_text(path) as fp:
            for line in fp:
                if stop_event is not None and stop_event.is_set():
                    break
                item = parse_replay_line(line)
                if item is None:
                    continue
                if (
                    regular_hours_only
                    and item.kind != WS_TR_CONDITION
                    and not is_regular_market_kst(item.timestamp)
                ):
                    continue

                if item.kind == WS_TR_CONDITION and item.condition is not None:
                    await on_condition(item.condition)
                elif item.kind == WS_TR_ORDERBOOK and item.orderbook is not None:
                    await on_orderbook(item.orderbook)
                elif item.kind == WS_TR_TRADE and item.trade is not None:
                    await on_trade(item.trade)
                elif item.kind == REPLAY_EVENT_REGIME and item.regime is not None and on_regime is not None:
                    await on_regime(item.regime)
                elif item.kind == REPLAY_EVENT_SUPPLY and item.supply is not None and on_supply is not None:
                    await on_supply(item.supply)

                processed += 1
                if (
                    progress_callback is not None
                    and progress_interval > 0
                    and processed % progress_interval == 0
                ):
                    progress_callback(processed)

        return processed

    async def stream(
        self,
        *,
        on_condition: Callable[[ConditionEvent], Awaitable[None]],
        on_orderbook: Callable[[OrderbookSnapshot], Awaitable[None]],
        on_trade: Callable[[TradeTick], Awaitable[None]],
        on_regime: Callable[[MarketRegimeSnapshot], Awaitable[None]] | None = None,
        on_supply: Callable[[ProgramSupplySnapshot], Awaitable[None]] | None = None,
        stop_event: asyncio.Event | None = None,
        regular_hours_only: bool = False,
    ) -> int:
        """Stream all loaded replay events chronologically at configured speed."""
        prev_ts: datetime | None = None
        processed = 0

        for item in self._items:
            if stop_event is not None and stop_event.is_set():
                break
            if (
                regular_hours_only
                and item.kind != WS_TR_CONDITION
                and not is_regular_market_kst(item.timestamp)
            ):
                continue

            if self._speed > 0.0 and prev_ts is not None:
                delta = (item.timestamp - prev_ts).total_seconds()
                if delta > 0:
                    await asyncio.sleep(delta / self._speed)

            if item.kind == WS_TR_CONDITION and item.condition is not None:
                await on_condition(item.condition)
            elif item.kind == WS_TR_ORDERBOOK and item.orderbook is not None:
                await on_orderbook(item.orderbook)
            elif item.kind == WS_TR_TRADE and item.trade is not None:
                await on_trade(item.trade)
            elif item.kind == REPLAY_EVENT_REGIME and item.regime is not None and on_regime is not None:
                await on_regime(item.regime)
            elif item.kind == REPLAY_EVENT_SUPPLY and item.supply is not None and on_supply is not None:
                await on_supply(item.supply)

            prev_ts = item.timestamp
            processed += 1

        return processed
