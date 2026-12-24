"""In-memory dashboard state store with non-blocking SSE fan-out."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import suppress
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any

from tape_pilot.models.symbol import normalize_symbol


class DashboardStateStore:
    """Tracks live bot status, watchlist, open positions, and LLM decision timeline for SSE."""

    def __init__(
        self,
        *,
        mode: str = "replay",
        preset: str = "aggressive",
        llm_provider: str = "mock",
        llm_model: str = "mock-tape-reader",
        market_data_source: str = "paper",
        execution_backend: str = "kiwoom_paper",
        daily_max_loss_pct: float = -5.0,
        max_decisions: int = 100,
    ) -> None:
        self._status: dict[str, Any] = {
            "mode": mode,
            "preset": preset,
            "llm_provider": llm_provider,
            "llm_model": llm_model,
            "market_data_source": market_data_source,
            "execution_backend": execution_backend,
            "ws_connected": False,
            "ws_data_connected": False,
            "ws_trade_connected": False,
            "dual_client_active": False,
            "active_conditions": [],
            "using_fallback": False,
            "new_buys_paused": False,
            "available_cash_krw": 0,
            "total_equity_krw": 0,
            "daily_realized_pnl_krw": 0.0,
            "daily_unrealized_pnl_krw": 0.0,
            "daily_pnl_pct": 0.0,
            "circuit_breaker_tripped": False,
            "daily_max_loss_pct": daily_max_loss_pct,
            "market_regime": "NEUTRAL",
            "market_regime_5m_pct": None,
            "market_regime_day_pct": None,
            "market_regime_source": "unknown",
            "market_regime_index_value": 0.0,
            "market_regime_is_stale": False,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        self._watchlist: list[dict[str, Any]] = []
        self._positions: list[dict[str, Any]] = []
        self._decisions: deque[dict[str, Any]] = deque(maxlen=max(10, max_decisions))
        self._trigger_statuses: dict[str, str] = {}
        self._summary: dict[str, Any] = {
            "trade_count": 0,
            "win_count": 0,
            "loss_count": 0,
            "win_rate_pct": 0.0,
            "avg_slippage_bps": 0.0,
            "avg_llm_latency_ms": 0.0,
        }
        self._last_export: dict[str, Any] | None = None
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def get_trigger_status(self, symbol: str) -> str:
        return self._trigger_statuses.get(normalize_symbol(symbol), "IDLE")

    def set_trigger_status(self, symbol: str, status_text: str) -> None:
        self._trigger_statuses[normalize_symbol(symbol)] = status_text

    def set_new_buys_paused(self, paused: bool) -> None:
        self._status["new_buys_paused"] = bool(paused)
        self._status["updated_at"] = datetime.now(UTC).isoformat()
        self.notify()

    def set_last_export(self, *, path: str, row_count: int) -> None:
        self._last_export = {
            "path": path,
            "row_count": row_count,
            "exported_at": datetime.now(UTC).isoformat(),
        }
        self._status["updated_at"] = datetime.now(UTC).isoformat()
        self.notify()

    def update_runtime(
        self,
        *,
        status_patch: dict[str, Any] | None = None,
        watchlist: list[dict[str, Any]] | None = None,
        positions: list[dict[str, Any]] | None = None,
        summary: dict[str, Any] | None = None,
        emit: bool = True,
    ) -> None:
        """Atomically update live dashboard sections and optionally broadcast to SSE clients."""
        if status_patch:
            self._status.update(status_patch)
        if watchlist is not None:
            self._watchlist = watchlist
        if positions is not None:
            self._positions = positions
        if summary is not None:
            self._summary.update(summary)
        self._status["updated_at"] = datetime.now(UTC).isoformat()
        if emit:
            self.notify()

    def record_decision(self, entry: dict[str, Any], *, emit: bool = True) -> None:
        """Prepend an LLM decision entry to the timeline (newest first)."""
        self._decisions.appendleft(dict(entry))
        self._status["updated_at"] = datetime.now(UTC).isoformat()
        if emit:
            self.notify()

    def get_state(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of all dashboard panels."""
        return deepcopy(
            {
                "status": self._status,
                "watchlist": self._watchlist,
                "positions": self._positions,
                "decisions": list(self._decisions),
                "summary": self._summary,
                "last_export": self._last_export,
            }
        )

    def subscribe(self, *, max_queue_size: int = 8) -> asyncio.Queue[dict[str, Any]]:
        """Register a new SSE subscriber queue."""
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=max(1, max_queue_size))
        self._subscribers.add(q)
        return q

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        """Unregister an SSE subscriber queue."""
        self._subscribers.discard(queue)

    def notify(self) -> None:
        """Push the latest state to all SSE subscribers without blocking the trading loop."""
        if not self._subscribers:
            return
        payload = self.get_state()
        for q in list(self._subscribers):
            if q.full():
                with suppress(asyncio.QueueEmpty):
                    q.get_nowait()
            with suppress(asyncio.QueueFull):
                q.put_nowait(payload)
