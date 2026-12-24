"""JSONL TickRecorder persisting raw Kiwoom 0B/0D packets under data/replays/."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from tape_pilot.models.market import (
    MarketRegimeSnapshot,
    OrderbookSnapshot,
    ProgramSupplySnapshot,
    TradeTick,
)
from tape_pilot.models.symbol import normalize_symbol


class TickRecorder:
    """Records raw 0B/0D WS packets plus regime and supply snapshots to JSONL for offline replay."""

    def __init__(
        self,
        output_path: Path | str | None = None,
        *,
        replay_dir: Path | str = Path("data/replays"),
        flush_every: int = 1,
    ) -> None:
        if output_path is not None:
            self._path = Path(output_path)
        else:
            ts_slug = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
            self._path = Path(replay_dir) / f"tape_{ts_slug}.jsonl"
        self._flush_every = max(1, flush_every)
        self._fp: TextIO | None = None
        self._count = 0

    @property
    def output_path(self) -> Path:
        return self._path

    @property
    def recorded_count(self) -> int:
        return self._count

    def _ensure_open(self) -> TextIO:
        if self._fp is None or self._fp.closed:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._fp = self._path.open("a", encoding="utf-8")
        return self._fp

    def _write_record(self, record: dict[str, Any]) -> None:
        fp = self._ensure_open()
        fp.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._count += 1
        if self._count % self._flush_every == 0:
            fp.flush()

    async def record_raw_frame(
        self,
        tr_type: str,
        item: str,
        values: dict[str, Any],
        *,
        timestamp: datetime | None = None,
    ) -> None:
        """Async hook compatible with KiwoomWSClient.on_raw_market_frame()."""
        record = {
            "ts": (timestamp or datetime.now(UTC)).isoformat(),
            "type": tr_type,
            "item": normalize_symbol(item),
            "values": values,
        }
        self._write_record(record)

    def record_trade(self, tick: TradeTick) -> None:
        """Record a normalized TradeTick in JSONL format."""
        self._write_record(
            {
                "ts": tick.timestamp.isoformat(),
                "type": "0B",
                "item": tick.symbol,
                "normalized": tick.model_dump(mode="json"),
            }
        )

    def record_orderbook(self, orderbook: OrderbookSnapshot) -> None:
        """Record a normalized OrderbookSnapshot in JSONL format."""
        self._write_record(
            {
                "ts": orderbook.timestamp.isoformat(),
                "type": "0D",
                "item": orderbook.symbol,
                "normalized": orderbook.model_dump(mode="json"),
            }
        )

    def record_regime(self, snapshot: MarketRegimeSnapshot) -> None:
        """Record a MarketRegimeSnapshot in JSONL format for exact offline replay."""
        ts = snapshot.updated_at or datetime.now(UTC)
        self._write_record(
            {
                "ts": ts.isoformat(),
                "type": "REGIME",
                "item": snapshot.source,
                "normalized": snapshot.model_dump(mode="json"),
            }
        )

    def record_supply(self, snapshot: ProgramSupplySnapshot) -> None:
        """Record a per-symbol ProgramSupplySnapshot in JSONL format for exact offline replay."""
        ts = snapshot.updated_at or datetime.now(UTC)
        self._write_record(
            {
                "ts": ts.isoformat(),
                "type": "SUPPLY",
                "item": normalize_symbol(snapshot.symbol),
                "normalized": snapshot.model_dump(mode="json"),
            }
        )

    def close(self) -> None:
        """Flush and close the underlying JSONL file."""
        if self._fp is not None and not self._fp.closed:
            self._fp.flush()
            self._fp.close()
            self._fp = None

    def __enter__(self) -> TickRecorder:
        self._ensure_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
