"""Real-time orderbook & trade flow feature aggregator producing FeatureSnapshots."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

from tape_pilot.config import MarketDataConfig
from tape_pilot.market_data.candles import SymbolCandleAggregator
from tape_pilot.market_data.ring_buffer import SymbolMarketBuffer
from tape_pilot.models.market import (
    FeatureSnapshot,
    MarketRegimeSnapshot,
    OrderbookFeatures,
    OrderbookLevel,
    OrderbookSnapshot,
    OrderbookWall,
    PriceContextFeatures,
    ProgramSupplySnapshot,
    TradeFlowFeatures,
    TradeTick,
)
from tape_pilot.models.symbol import normalize_symbol
from tape_pilot.screener.base import WatchlistMetadata

MAX_BID_ASK_RATIO = 10.0

MetadataProvider = Callable[[str], WatchlistMetadata | None]
RegimeProvider = Callable[[datetime], MarketRegimeSnapshot | None]
SupplyProvider = Callable[[str, datetime], ProgramSupplySnapshot | None]


def detect_orderbook_wall(
    levels: list[OrderbookLevel],
    *,
    side: str,
    multiplier_threshold: float,
) -> OrderbookWall | None:
    """Detect heavy liquidity wall within top-5 orderbook levels.

    A level qualifies as a wall when its quantity is at least `multiplier_threshold` times
    the average quantity across the available top-5 levels.
    """
    top5 = levels[:5]
    if len(top5) < 2:
        return None
    total_qty = sum(lv.quantity for lv in top5)
    if total_qty <= 0:
        return None

    avg_qty = total_qty / len(top5)
    best_idx, best_level = max(enumerate(top5), key=lambda pair: pair[1].quantity)
    if best_level.quantity <= 0 or avg_qty <= 0:
        return None

    multiplier = best_level.quantity / avg_qty
    if multiplier < multiplier_threshold:
        return None

    return OrderbookWall(
        side=side,
        level=best_idx + 1,
        price=best_level.price,
        quantity=best_level.quantity,
        share_ratio=round(best_level.quantity / total_qty, 4),
        multiplier=round(multiplier, 2),
    )


def compute_orderbook_features(
    orderbook: OrderbookSnapshot | None,
    *,
    wall_volume_multiplier: float = 2.5,
) -> OrderbookFeatures:
    """Aggregate 1~5 level orderbook imbalance, spread ticks, and bid/ask wall metrics."""
    if orderbook is None:
        return OrderbookFeatures()

    bids_5 = orderbook.bids[:5]
    asks_5 = orderbook.asks[:5]
    bid_total_3 = sum(lv.quantity for lv in bids_5[:3])
    ask_total_3 = sum(lv.quantity for lv in asks_5[:3])
    bid_total = sum(lv.quantity for lv in bids_5)
    ask_total = sum(lv.quantity for lv in asks_5)

    if bid_total == 0 and ask_total == 0:
        ratio = 1.0
        imbalance = 0.0
    elif ask_total == 0:
        ratio = MAX_BID_ASK_RATIO
        imbalance = 1.0
    else:
        ratio = min(MAX_BID_ASK_RATIO, bid_total / ask_total)
        imbalance = (bid_total - ask_total) / (bid_total + ask_total)

    return OrderbookFeatures(
        best_bid=orderbook.best_bid or 0,
        best_ask=orderbook.best_ask or 0,
        bid_total_3=bid_total_3,
        ask_total_3=ask_total_3,
        bid_total_5=bid_total,
        ask_total_5=ask_total,
        bid_ask_ratio_5=round(ratio, 4),
        imbalance_5=round(imbalance, 4),
        spread_ticks=orderbook.spread_ticks or 0,
        bid_wall=detect_orderbook_wall(
            bids_5, side="BID", multiplier_threshold=wall_volume_multiplier
        ),
        ask_wall=detect_orderbook_wall(
            asks_5, side="ASK", multiplier_threshold=wall_volume_multiplier
        ),
    )


class MarketDataEngine:
    """Aggregates real-time 0B trades, 0D orderbooks, local 1m/3m candles, and cached regime/supply."""

    def __init__(
        self,
        config: MarketDataConfig | None = None,
        *,
        metadata_provider: MetadataProvider | None = None,
        regime_provider: RegimeProvider | None = None,
        supply_provider: SupplyProvider | None = None,
    ) -> None:
        self._config = config or MarketDataConfig()
        self._metadata_provider = metadata_provider
        self._regime_provider = regime_provider
        self._supply_provider = supply_provider
        self._buffers: dict[str, SymbolMarketBuffer] = {}
        self._candles: dict[str, SymbolCandleAggregator] = {}
        self._latest_snapshots: dict[str, FeatureSnapshot] = {}

    def _get_or_create_buffer(self, symbol: str) -> SymbolMarketBuffer:
        norm = normalize_symbol(symbol)
        buf = self._buffers.get(norm)
        if buf is None:
            buf = SymbolMarketBuffer(
                norm,
                short_window_seconds=self._config.short_window_seconds,
                medium_window_seconds=self._config.medium_window_seconds,
                long_window_seconds=self._config.long_window_seconds,
                max_ticks=self._config.max_ticks_per_symbol,
            )
            self._buffers[norm] = buf
        return buf

    def _get_or_create_candles(self, symbol: str) -> SymbolCandleAggregator:
        norm = normalize_symbol(symbol)
        agg = self._candles.get(norm)
        if agg is None:
            agg = SymbolCandleAggregator(
                norm,
                max_1m_candles=self._config.max_1m_candles,
                max_3m_candles=self._config.max_3m_candles,
                recent_3m_high_lookback=self._config.recent_3m_high_lookback,
                ema_fast_period=self._config.ema_fast_period,
                ema_slow_period=self._config.ema_slow_period,
            )
            self._candles[norm] = agg
        return agg

    def get_buffer(self, symbol: str) -> SymbolMarketBuffer | None:
        return self._buffers.get(normalize_symbol(symbol))

    def get_candle_aggregator(self, symbol: str) -> SymbolCandleAggregator | None:
        return self._candles.get(normalize_symbol(symbol))

    def remove_symbol(self, symbol: str) -> None:
        norm = normalize_symbol(symbol)
        self._buffers.pop(norm, None)
        self._candles.pop(norm, None)
        self._latest_snapshots.pop(norm, None)

    def on_trade(self, tick: TradeTick) -> FeatureSnapshot:
        """Ingest a 0B TradeTick synchronously (0ms) and return updated FeatureSnapshot."""
        buf = self._get_or_create_buffer(tick.symbol)
        buf.add_trade(tick)
        self._get_or_create_candles(buf.symbol).add_trade(tick)
        snapshot = self._build_snapshot(buf, now=tick.timestamp)
        self._latest_snapshots[buf.symbol] = snapshot
        return snapshot

    def on_orderbook(self, orderbook: OrderbookSnapshot) -> FeatureSnapshot:
        """Ingest a 0D OrderbookSnapshot synchronously and return updated FeatureSnapshot."""
        buf = self._get_or_create_buffer(orderbook.symbol)
        buf.update_orderbook(orderbook)
        snapshot = self._build_snapshot(buf, now=orderbook.timestamp)
        self._latest_snapshots[buf.symbol] = snapshot
        return snapshot

    async def handle_trade(self, tick: TradeTick) -> FeatureSnapshot:
        """Async handler compatible with KiwoomWSClient.on_trade()."""
        return self.on_trade(tick)

    async def handle_orderbook(self, orderbook: OrderbookSnapshot) -> FeatureSnapshot:
        """Async handler compatible with KiwoomWSClient.on_orderbook()."""
        return self.on_orderbook(orderbook)

    def get_snapshot(
        self,
        symbol: str,
        *,
        now: datetime | None = None,
    ) -> FeatureSnapshot | None:
        """Compute fresh FeatureSnapshot for a symbol at timestamp `now`."""
        buf = self._buffers.get(normalize_symbol(symbol))
        if buf is None:
            return None
        snapshot = self._build_snapshot(buf, now=now)
        self._latest_snapshots[buf.symbol] = snapshot
        return snapshot

    def get_all_snapshots(self, *, now: datetime | None = None) -> dict[str, FeatureSnapshot]:
        """Return fresh FeatureSnapshots for all tracked symbols."""
        return {
            sym: self._build_snapshot(buf, now=now)
            for sym, buf in self._buffers.items()
        }

    def _build_snapshot(
        self,
        buf: SymbolMarketBuffer,
        *,
        now: datetime | None = None,
    ) -> FeatureSnapshot:
        ref = now or buf.last_timestamp or datetime.now(UTC)
        w10, w_prev10, w1m, w5m = buf.summarize_windows(now=ref)

        # Execution strength change rate (%) and raw %p diff vs prior 10s window (fallback: 1m)
        if (w_prev10.buy_vol + w_prev10.sell_vol) > 0:
            baseline_strength = w_prev10.exec_strength
        else:
            baseline_strength = w1m.exec_strength

        exec_strength_diff_10s = w10.exec_strength - baseline_strength
        if baseline_strength > 0:
            exec_strength_delta = (exec_strength_diff_10s / baseline_strength) * 100.0
        else:
            exec_strength_delta = 0.0

        dir_vol_10s = w10.buy_vol + w10.sell_vol
        buy_vol_ratio_10s = (w10.buy_vol / dir_vol_10s) if dir_vol_10s > 0 else 0.5
        dir_vol_1m = w1m.buy_vol + w1m.sell_vol
        buy_vol_ratio_1m = (w1m.buy_vol / dir_vol_1m) if dir_vol_1m > 0 else 0.5

        tps_10s = w10.tick_count / self._config.short_window_seconds
        tps_1m = w1m.tick_count / self._config.medium_window_seconds
        tick_accel = (tps_10s / tps_1m) if tps_1m > 0 else 0.0
        window_span_sec = (
            max(0.0, (ref - buf.first_seen_at).total_seconds())
            if buf.first_seen_at is not None
            else 0.0
        )

        ob_features = compute_orderbook_features(
            buf.latest_orderbook,
            wall_volume_multiplier=self._config.wall_volume_multiplier,
        )

        trade_flow = TradeFlowFeatures(
            tick_count_10s=w10.tick_count,
            tick_count_1m=w1m.tick_count,
            buy_vol_10s=w10.buy_vol,
            sell_vol_10s=w10.sell_vol,
            buy_vol_1m=w1m.buy_vol,
            sell_vol_1m=w1m.sell_vol,
            buy_vol_ratio_10s=round(buy_vol_ratio_10s, 4),
            buy_vol_ratio_1m=round(buy_vol_ratio_1m, 4),
            exec_strength_10s=round(w10.exec_strength, 2),
            exec_strength_1m=round(w1m.exec_strength, 2),
            exec_strength_delta=round(exec_strength_delta, 2),
            exec_strength_diff_10s=round(exec_strength_diff_10s, 2),
            ticks_per_sec_10s=round(tps_10s, 3),
            ticks_per_sec_1m=round(tps_1m, 3),
            tick_acceleration=round(tick_accel, 3),
            window_span_sec=round(window_span_sec, 2),
        )

        last_price = buf.last_price
        from_high_1m_pct = (
            ((last_price - w1m.high) / w1m.high) * 100.0
            if last_price > 0 and w1m.high > 0
            else 0.0
        )
        from_day_high_pct = (
            ((last_price - buf.day_high) / buf.day_high) * 100.0
            if last_price > 0 and buf.day_high > 0
            else 0.0
        )
        breakout_1m_high = (
            last_price > 0 and w1m.prior_high > 0 and last_price > w1m.prior_high
        )
        breakdown_1m_low = (
            last_price > 0 and w1m.prior_low > 0 and last_price < w1m.prior_low
        )

        price_context = PriceContextFeatures(
            last_price=last_price,
            vwap=round(buf.vwap, 2),
            vwap_deviation_pct=round(buf.vwap_deviation_pct, 4),
            change_pct=buf.latest_change_pct,
            high_1m=w1m.high,
            low_1m=w1m.low,
            high_5m=w5m.high,
            low_5m=w5m.low,
            session_open=buf.session_open,
            day_high=buf.day_high,
            day_low=buf.day_low,
            from_high_1m_pct=round(from_high_1m_pct, 4),
            from_day_high_pct=round(from_day_high_pct, 4),
            breakout_1m_high=breakout_1m_high,
            breakdown_1m_low=breakdown_1m_low,
        )

        candle_agg = self._candles.get(buf.symbol)
        candle_features = (
            candle_agg.compute_features(last_price=last_price)
            if candle_agg is not None
            else self._get_or_create_candles(buf.symbol).compute_features(last_price=last_price)
        )
        market_regime = self._regime_provider(ref) if self._regime_provider is not None else None
        program_supply = (
            self._supply_provider(buf.symbol, ref) if self._supply_provider is not None else None
        )

        detection_source = ""
        detected_elapsed_sec = 0.0
        reentry_count = 0
        if self._metadata_provider is not None:
            meta = self._metadata_provider(buf.symbol)
            if meta is not None:
                detection_source = meta.detection_source
                detected_elapsed_sec = max(0.0, (ref - meta.first_detected_at).total_seconds())
                reentry_count = meta.reentry_count

        return FeatureSnapshot(
            symbol=buf.symbol,
            timestamp=ref,
            orderbook=ob_features,
            trade_flow=trade_flow,
            price_context=price_context,
            candles=candle_features,
            market_regime=market_regime,
            program_supply=program_supply,
            detection_source=detection_source,
            detected_elapsed_sec=round(detected_elapsed_sec, 2),
            reentry_count=reentry_count,
        )
