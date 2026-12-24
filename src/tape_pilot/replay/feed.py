"""Offline JSONL ReplayFeed streaming mixed 02 (condition), 0B (trade), and 0D (orderbook) events."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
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
    def from_jsonl(cls, path: Path | str, *, speed: float = 0.0) -> ReplayFeed:
        """Load events from a plain `.jsonl` or gzipped `.jsonl.gz` replay recording."""
        from tape_pilot.market_data.recorder import open_jsonl_text

        loaded: list[ReplayItem] = []
        with open_jsonl_text(path) as fp:
            for line in fp:
                parsed = parse_replay_line(line)
                if parsed is not None:
                    loaded.append(parsed)
        return cls(loaded, speed=speed)

    async def stream(
        self,
        *,
        on_condition: Callable[[ConditionEvent], Awaitable[None]],
        on_orderbook: Callable[[OrderbookSnapshot], Awaitable[None]],
        on_trade: Callable[[TradeTick], Awaitable[None]],
        on_regime: Callable[[MarketRegimeSnapshot], Awaitable[None]] | None = None,
        on_supply: Callable[[ProgramSupplySnapshot], Awaitable[None]] | None = None,
        stop_event: asyncio.Event | None = None,
    ) -> int:
        """Stream all loaded replay events chronologically at configured speed."""
        prev_ts: datetime | None = None
        processed = 0

        for item in self._items:
            if stop_event is not None and stop_event.is_set():
                break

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
