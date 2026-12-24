"""0ms local 1-minute & 3-minute OHLCV candle aggregator built strictly from incoming 0B ticks."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone

from tape_pilot.models.market import CandleBar, CandleFeatures, TradeTick
from tape_pilot.models.symbol import normalize_symbol

_KST = timezone(timedelta(hours=9))


def floor_candle_bucket(ts: datetime, interval_minutes: int) -> datetime:
    """Align timestamp to KRX minute bucket start (e.g. 09:00, 09:03, 09:06 KST)."""
    if interval_minutes < 1:
        raise ValueError(f"interval_minutes must be >= 1, got {interval_minutes}")
    aware = ts if ts.tzinfo is not None else ts.replace(tzinfo=UTC)
    kst = aware.astimezone(_KST)
    floored_min = (kst.minute // interval_minutes) * interval_minutes
    return kst.replace(minute=floored_min, second=0, microsecond=0)


def compute_ema(values: Sequence[float], period: int) -> float | None:
    """Compute standard exponential moving average (SMA-seeded); returns None if insufficient bars."""
    if period < 1 or len(values) < period:
        return None
    sma = sum(values[:period]) / period
    ema = sma
    k = 2.0 / (period + 1)
    for val in values[period:]:
        ema = (val * k) + (ema * (1.0 - k))
    return ema


@dataclass(slots=True)
class _MutableCandle:
    bucket_start: datetime
    interval_minutes: int
    open: int
    high: int
    low: int
    close: int
    volume: int
    tick_count: int

    def update(self, price: int, volume: int) -> None:
        if price > self.high:
            self.high = price
        if price < self.low:
            self.low = price
        self.close = price
        self.volume += volume
        self.tick_count += 1

    def freeze(self) -> CandleBar:
        return CandleBar(
            bucket_start=self.bucket_start,
            interval_minutes=self.interval_minutes,
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            volume=self.volume,
            tick_count=self.tick_count,
        )


class _IntervalCandleSeries:
    """Bounded in-memory OHLCV candle series for one timeframe (1m or 3m)."""

    def __init__(self, interval_minutes: int, *, max_bars: int = 120) -> None:
        self._interval = interval_minutes
        self._closed: deque[CandleBar] = deque(maxlen=max(1, max_bars))
        self._current: _MutableCandle | None = None

    @property
    def closed_bars(self) -> tuple[CandleBar, ...]:
        return tuple(self._closed)

    @property
    def current_bar(self) -> CandleBar | None:
        return self._current.freeze() if self._current is not None else None

    @property
    def total_bars_count(self) -> int:
        return len(self._closed) + (1 if self._current is not None else 0)

    def add_trade(self, price: int, volume: int, timestamp: datetime) -> None:
        """Ingest one trade tick in O(1) time without any I/O."""
        if price <= 0 or volume <= 0:
            return
        bucket = floor_candle_bucket(timestamp, self._interval)
        if self._current is None:
            self._current = _MutableCandle(
                bucket_start=bucket,
                interval_minutes=self._interval,
                open=price,
                high=price,
                low=price,
                close=price,
                volume=volume,
                tick_count=1,
            )
            return

        if bucket == self._current.bucket_start:
            self._current.update(price, volume)
        elif bucket > self._current.bucket_start:
            self._closed.append(self._current.freeze())
            self._current = _MutableCandle(
                bucket_start=bucket,
                interval_minutes=self._interval,
                open=price,
                high=price,
                low=price,
                close=price,
                volume=volume,
                tick_count=1,
            )
        # Out-of-order ticks older than the active bucket are ignored safely.

    def all_closes(self) -> list[float]:
        closes = [float(b.close) for b in self._closed]
        if self._current is not None:
            closes.append(float(self._current.close))
        return closes

    def last_closed_bar(self) -> CandleBar | None:
        return self._closed[-1] if self._closed else None

    def recent_closed_high(self, lookback: int) -> int | None:
        if not self._closed or lookback < 1:
            return None
        bars = list(self._closed)[-lookback:]
        return max(b.high for b in bars)


class SymbolCandleAggregator:
    """Per-symbol 0ms 1-minute & 3-minute candle builder and derived scalping feature calculator.

    Warmup behavior:
      - Returns `None` / `"NEUTRAL"` for metrics lacking enough bars so early entries are never
        blindly blocked during initial session warmup.
    """

    def __init__(
        self,
        symbol: str,
        *,
        max_1m_candles: int = 120,
        max_3m_candles: int = 120,
        recent_3m_high_lookback: int = 10,
        ema_fast_period: int = 5,
        ema_slow_period: int = 20,
    ) -> None:
        self.symbol = normalize_symbol(symbol)
        self._series_1m = _IntervalCandleSeries(1, max_bars=max_1m_candles)
        self._series_3m = _IntervalCandleSeries(3, max_bars=max_3m_candles)
        self._lookback_3m = max(1, recent_3m_high_lookback)
        self._ema_fast = max(2, ema_fast_period)
        self._ema_slow = max(self._ema_fast + 1, ema_slow_period)
        self._last_price: int = 0

    @property
    def bars_1m(self) -> tuple[CandleBar, ...]:
        return self._series_1m.closed_bars

    @property
    def bars_3m(self) -> tuple[CandleBar, ...]:
        return self._series_3m.closed_bars

    @property
    def current_1m(self) -> CandleBar | None:
        return self._series_1m.current_bar

    @property
    def current_3m(self) -> CandleBar | None:
        return self._series_3m.current_bar

    def add_trade(self, tick: TradeTick) -> None:
        """Update both 1m and 3m candle series from a 0B TradeTick in O(1) memory/CPU."""
        self._last_price = tick.price
        self._series_1m.add_trade(tick.price, tick.volume, tick.timestamp)
        self._series_3m.add_trade(tick.price, tick.volume, tick.timestamp)

    def compute_features(self, *, last_price: int | None = None) -> CandleFeatures:
        """Compute EMA5/EMA20 (3m), trend alignment, recent 3m high distance, and last 1m candle shape."""
        ref_price = last_price if (last_price is not None and last_price > 0) else self._last_price

        closes_3m = self._series_3m.all_closes()
        ema5 = compute_ema(closes_3m, self._ema_fast)
        ema20 = compute_ema(closes_3m, self._ema_slow)

        is_3m_uptrend: bool | None = None
        trend_label = "NEUTRAL"
        if ema5 is not None and ema20 is not None:
            if ema5 > ema20:
                is_3m_uptrend = True
                trend_label = "UPTREND"
            elif ema5 < ema20:
                is_3m_uptrend = False
                trend_label = "DOWNTREND"

        recent_3m_high = self._series_3m.recent_closed_high(self._lookback_3m)
        dist_from_3m_high_pct: float | None = None
        if recent_3m_high is not None and recent_3m_high > 0 and ref_price > 0:
            dist_from_3m_high_pct = round(
                ((ref_price - recent_3m_high) / recent_3m_high) * 100.0,
                4,
            )

        last_1m = self._series_1m.last_closed_bar()
        upper_wick_ratio: float | None = None
        body_pct: float | None = None
        if last_1m is not None:
            candle_range = last_1m.high - last_1m.low
            if candle_range > 0:
                upper_wick = last_1m.high - max(last_1m.open, last_1m.close)
                upper_wick_ratio = round(max(0.0, min(1.0, upper_wick / candle_range)), 4)
            else:
                upper_wick_ratio = 0.0
            if last_1m.open > 0:
                body_pct = round(((last_1m.close - last_1m.open) / last_1m.open) * 100.0, 4)

        return CandleFeatures(
            bars_1m_count=self._series_1m.total_bars_count,
            bars_3m_count=self._series_3m.total_bars_count,
            ema5_3m=round(ema5, 2) if ema5 is not None else None,
            ema20_3m=round(ema20, 2) if ema20 is not None else None,
            is_3m_uptrend=is_3m_uptrend,
            trend_3m_label=trend_label,
            recent_3m_high=recent_3m_high,
            dist_from_3m_high_pct=dist_from_3m_high_pct,
            last_1m_upper_wick_ratio=upper_wick_ratio,
            last_1m_body_pct=body_pct,
        )
