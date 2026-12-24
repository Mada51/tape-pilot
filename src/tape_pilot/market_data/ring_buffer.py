"""Per-symbol sliding window ring buffers (10s / 1m / 5m) and intraday VWAP accumulator."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from tape_pilot.models.market import OrderbookSnapshot, TradeDirection, TradeTick
from tape_pilot.models.symbol import normalize_symbol

MAX_EXEC_STRENGTH = 500.0


def compute_exec_strength(buy_vol: int, sell_vol: int) -> float:
    """Compute trade execution strength (buy_vol / sell_vol * 100), capped at 500.0."""
    if buy_vol <= 0 and sell_vol <= 0:
        return 100.0
    if sell_vol <= 0:
        return MAX_EXEC_STRENGTH
    return min(MAX_EXEC_STRENGTH, (buy_vol / sell_vol) * 100.0)


@dataclass(slots=True)
class WindowTradeSummary:
    """Computed metrics for a single sliding time window."""

    tick_count: int
    buy_vol: int
    sell_vol: int
    high: int
    low: int
    prior_high: int
    prior_low: int
    exec_strength: float


class SymbolMarketBuffer:
    """In-memory sliding window ring buffer (10s / 1m / 5m) & intraday VWAP for one symbol."""

    def __init__(
        self,
        symbol: str,
        *,
        short_window_seconds: int = 10,
        medium_window_seconds: int = 60,
        long_window_seconds: int = 300,
        max_ticks: int = 5000,
    ) -> None:
        if not (short_window_seconds < medium_window_seconds < long_window_seconds):
            raise ValueError("Window sizes must satisfy short < medium < long")

        self.symbol = normalize_symbol(symbol)
        self.short_sec = short_window_seconds
        self.medium_sec = medium_window_seconds
        self.long_sec = long_window_seconds
        self._max_ticks = max_ticks

        self._ticks_5m: deque[TradeTick] = deque()
        self._latest_orderbook: OrderbookSnapshot | None = None
        self._last_price: int = 0
        self._last_timestamp: datetime | None = None
        self._first_seen_at: datetime | None = None
        self._session_open: int = 0
        self._day_high: int = 0
        self._day_low: int = 0
        self._latest_change_pct: float | None = None

        # Exchange-reported cumulative volume (0B FID 13) & trading value in KRW (0B FID 14 * 1e6)
        self._latest_cum_volume: int = 0
        self._latest_cum_trading_value: int = 0

        # Fallback local VWAP accumulators (exact sum(price * vol) / sum(vol) since subscription)
        self._vwap_pv: int = 0
        self._vwap_vol: int = 0

    @property
    def latest_orderbook(self) -> OrderbookSnapshot | None:
        return self._latest_orderbook

    @property
    def last_price(self) -> int:
        return self._last_price

    @property
    def last_timestamp(self) -> datetime | None:
        return self._last_timestamp

    @property
    def first_seen_at(self) -> datetime | None:
        return self._first_seen_at

    @property
    def session_open(self) -> int:
        return self._session_open

    @property
    def session_high(self) -> int:
        """Alias for intraday session high (`day_high`), initialized from 0B FID 17."""
        return self._day_high

    @property
    def day_high(self) -> int:
        return self._day_high

    @property
    def day_low(self) -> int:
        return self._day_low

    @property
    def latest_change_pct(self) -> float | None:
        return self._latest_change_pct

    @property
    def vwap(self) -> float:
        """Return real intraday cumulative VWAP from 0B FID 14/13, falling back to local VWAP."""
        if self._latest_cum_volume > 0 and self._latest_cum_trading_value > 0:
            exchange_vwap = self._latest_cum_trading_value / self._latest_cum_volume
            if self._last_price <= 0 or (
                0.5 * self._last_price <= exchange_vwap <= 2.0 * self._last_price
            ):
                return exchange_vwap
        if self._vwap_vol <= 0:
            return 0.0
        return self._vwap_pv / self._vwap_vol

    @property
    def vwap_deviation_pct(self) -> float:
        current_vwap = self.vwap
        if current_vwap <= 0.0 or self._last_price <= 0:
            return 0.0
        return ((self._last_price - current_vwap) / current_vwap) * 100.0

    def add_trade(self, tick: TradeTick) -> None:
        """Append a trade tick, update intraday VWAP & session OHLC, and prune expired 5m entries."""
        if len(self._ticks_5m) >= self._max_ticks:
            self._ticks_5m.popleft()
        self._ticks_5m.append(tick)

        if self._first_seen_at is None:
            self._first_seen_at = tick.timestamp
        self._last_price = tick.price
        self._last_timestamp = tick.timestamp

        if tick.session_open > 0:
            self._session_open = tick.session_open

        high_candidate = max(tick.price, tick.session_high, tick.session_open)
        if high_candidate > self._day_high:
            self._day_high = high_candidate

        low_candidates = [tick.price]
        if tick.session_low > 0:
            low_candidates.append(tick.session_low)
        if tick.session_open > 0:
            low_candidates.append(tick.session_open)
        low_candidate = min(low_candidates)
        if self._day_low == 0 or low_candidate < self._day_low:
            self._day_low = low_candidate

        if tick.change_pct is not None:
            self._latest_change_pct = tick.change_pct

        if tick.cum_volume > 0 and tick.cum_trading_value > 0:
            self._latest_cum_volume = tick.cum_volume
            self._latest_cum_trading_value = tick.cum_trading_value

        self._vwap_pv += tick.price * tick.volume
        self._vwap_vol += tick.volume

        self.prune(tick.timestamp)

    def update_orderbook(self, orderbook: OrderbookSnapshot) -> None:
        """Store latest orderbook snapshot and advance latest timestamp if newer."""
        self._latest_orderbook = orderbook
        if self._first_seen_at is None:
            self._first_seen_at = orderbook.timestamp
        if self._last_timestamp is None or orderbook.timestamp > self._last_timestamp:
            self._last_timestamp = orderbook.timestamp

    def prune(self, now: datetime) -> None:
        """Drop ticks older than `long_window_seconds` from the 5m ring buffer."""
        cutoff = now - timedelta(seconds=self.long_sec)
        while self._ticks_5m and self._ticks_5m[0].timestamp < cutoff:
            self._ticks_5m.popleft()

    def get_ticks_in_window(
        self,
        window_seconds: int,
        *,
        now: datetime | None = None,
    ) -> list[TradeTick]:
        """Return ticks whose timestamp falls within `[now - window_seconds, now]`."""
        ref = now or self._last_timestamp or datetime.now(UTC)
        self.prune(ref)
        cutoff = ref - timedelta(seconds=window_seconds)
        return [t for t in self._ticks_5m if cutoff <= t.timestamp <= ref]

    def get_ticks_in_range(
        self,
        start_offset_seconds: int,
        end_offset_seconds: int,
        *,
        now: datetime | None = None,
    ) -> list[TradeTick]:
        """Return ticks in `[now - start_offset_seconds, now - end_offset_seconds)`."""
        ref = now or self._last_timestamp or datetime.now(UTC)
        self.prune(ref)
        start_ts = ref - timedelta(seconds=start_offset_seconds)
        end_ts = ref - timedelta(seconds=end_offset_seconds)
        return [t for t in self._ticks_5m if start_ts <= t.timestamp < end_ts]

    @staticmethod
    def summarize_ticks(ticks: list[TradeTick]) -> WindowTradeSummary:
        """Summarize directional volumes, high/low, prior high/low, and execution strength."""
        if not ticks:
            return WindowTradeSummary(
                tick_count=0,
                buy_vol=0,
                sell_vol=0,
                high=0,
                low=0,
                prior_high=0,
                prior_low=0,
                exec_strength=100.0,
            )

        buy_vol = 0
        sell_vol = 0
        high = ticks[0].price
        low = ticks[0].price

        for t in ticks:
            if t.direction == TradeDirection.BUY:
                buy_vol += t.volume
            elif t.direction == TradeDirection.SELL:
                sell_vol += t.volume
            if t.price > high:
                high = t.price
            if t.price < low:
                low = t.price

        if len(ticks) >= 2:
            prior_prices = [t.price for t in ticks[:-1]]
            prior_high = max(prior_prices)
            prior_low = min(prior_prices)
        else:
            prior_high = 0
            prior_low = 0

        return WindowTradeSummary(
            tick_count=len(ticks),
            buy_vol=buy_vol,
            sell_vol=sell_vol,
            high=high,
            low=low,
            prior_high=prior_high,
            prior_low=prior_low,
            exec_strength=compute_exec_strength(buy_vol, sell_vol),
        )

    def summarize_windows(
        self,
        *,
        now: datetime | None = None,
    ) -> tuple[WindowTradeSummary, WindowTradeSummary, WindowTradeSummary, WindowTradeSummary]:
        """Return summaries for (10s, prev_10s, 1m, 5m) windows."""
        ref = now or self._last_timestamp or datetime.now(UTC)
        ticks_10s = self.get_ticks_in_window(self.short_sec, now=ref)
        ticks_prev_10s = self.get_ticks_in_range(self.short_sec * 2, self.short_sec, now=ref)
        ticks_1m = self.get_ticks_in_window(self.medium_sec, now=ref)
        ticks_5m = self.get_ticks_in_window(self.long_sec, now=ref)
        return (
            self.summarize_ticks(ticks_10s),
            self.summarize_ticks(ticks_prev_10s),
            self.summarize_ticks(ticks_1m),
            self.summarize_ticks(ticks_5m),
        )
