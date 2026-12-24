"""Unit tests for Stage-1 local TriggerEngine (pre-gates, fast-track, cooldown, held urgent triggers)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from tape_pilot.config import StrategyConfig
from tape_pilot.llm_agent.triggers import TriggerEngine
from tape_pilot.models.decision import PersonalityPreset, TriggerType
from tape_pilot.models.market import (
    FeatureSnapshot,
    OrderbookFeatures,
    PriceContextFeatures,
    TradeFlowFeatures,
)
from tape_pilot.models.order import Position


def _make_snapshot(
    *,
    symbol: str = "005930",
    ts: datetime,
    bid_ask_ratio_5: float = 0.85,
    bid_total_3: int = 10_000,
    spread_ticks: int = 1,
    tick_count_10s: int = 25,
    buy_vol_ratio_10s: float = 0.72,
    exec_strength_10s: float = 160.0,
    exec_strength_diff_10s: float = 20.0,
    ticks_per_sec_10s: float = 2.5,
    tick_acceleration: float = 1.8,
    window_span_sec: float = 65.0,
    vwap_deviation_pct: float = 1.2,
    from_high_1m_pct: float = -0.1,
    breakout_1m_high: bool = True,
    detected_elapsed_sec: float = 20.0,
) -> FeatureSnapshot:
    return FeatureSnapshot(
        symbol=symbol,
        timestamp=ts,
        orderbook=OrderbookFeatures(
            best_bid=71_200,
            best_ask=71_300,
            bid_total_3=bid_total_3,
            ask_total_3=12_000,
            bid_total_5=15_000,
            ask_total_5=18_000,
            bid_ask_ratio_5=bid_ask_ratio_5,
            spread_ticks=spread_ticks,
        ),
        trade_flow=TradeFlowFeatures(
            tick_count_10s=tick_count_10s,
            tick_count_1m=80,
            buy_vol_10s=7_200,
            sell_vol_10s=2_800,
            buy_vol_ratio_10s=buy_vol_ratio_10s,
            buy_vol_ratio_1m=0.60,
            exec_strength_10s=exec_strength_10s,
            exec_strength_1m=130.0,
            exec_strength_diff_10s=exec_strength_diff_10s,
            ticks_per_sec_10s=ticks_per_sec_10s,
            ticks_per_sec_1m=1.3,
            tick_acceleration=tick_acceleration,
            window_span_sec=window_span_sec,
        ),
        price_context=PriceContextFeatures(
            last_price=71_300,
            vwap=70_450.0,
            vwap_deviation_pct=vwap_deviation_pct,
            high_1m=71_300,
            low_1m=70_800,
            day_high=71_300,
            from_high_1m_pct=from_high_1m_pct,
            from_day_high_pct=0.0,
            breakout_1m_high=breakout_1m_high,
        ),
        detection_source="condition:TAPE_EARLY_BREAK",
        detected_elapsed_sec=detected_elapsed_sec,
        reentry_count=0,
    )


def test_blocks_fake_bid_wall_wash_pre_gate() -> None:
    t0 = datetime(2026, 12, 23, 0, 5, 0, tzinfo=UTC)
    engine = TriggerEngine(StrategyConfig(preset=PersonalityPreset.AGGRESSIVE))
    engine.register_symbol("005930", subscribed_at=t0)

    # Fake bid wall: bid_ask_ratio_5 = 4.0 (> 3.5) AND buy_vol_ratio_10s = 0.45 (< 0.55)
    snap = _make_snapshot(
        ts=t0 + timedelta(seconds=10),
        bid_ask_ratio_5=4.0,
        buy_vol_ratio_10s=0.45,
    )
    res = engine.evaluate(snap, now=t0 + timedelta(seconds=10))
    assert res.triggered is False
    assert res.block_reason is not None
    assert "fake_bid_wall_wash" in res.block_reason


def test_blocks_during_5s_warmup_then_fires_fast_track_immediately() -> None:
    t0 = datetime(2026, 12, 23, 0, 5, 0, tzinfo=UTC)
    engine = TriggerEngine(StrategyConfig(preset=PersonalityPreset.AGGRESSIVE))
    engine.register_symbol("005930", subscribed_at=t0)

    # At t0 + 3s (< 5s warmup) -> blocked
    snap_early = _make_snapshot(ts=t0 + timedelta(seconds=3), window_span_sec=3.0)
    res_early = engine.evaluate(snap_early, now=t0 + timedelta(seconds=3))
    assert res_early.triggered is False
    assert res_early.block_reason is not None
    assert "warmup_or_low_ticks" in res_early.block_reason

    # At t0 + 5.5s (>= 5s warmup) -> fast-track fires immediately!
    snap_ready = _make_snapshot(ts=t0 + timedelta(seconds=5.5), window_span_sec=5.5)
    res_ready = engine.evaluate(snap_ready, now=t0 + timedelta(seconds=5.5))
    assert res_ready.triggered is True
    assert res_ready.is_fast_track is True
    assert res_ready.event is not None
    assert res_ready.event.trigger_type == TriggerType.ENTRY_FAST_TRACK


def test_pre_gates_block_wide_spread_vwap_range_and_stale_fade() -> None:
    t0 = datetime(2026, 12, 23, 0, 5, 0, tzinfo=UTC)
    engine = TriggerEngine(StrategyConfig(preset=PersonalityPreset.AGGRESSIVE))
    engine.register_symbol("005930", subscribed_at=t0)
    t_ok = t0 + timedelta(seconds=15)

    # Spread > 2 ticks
    r_spread = engine.evaluate(_make_snapshot(ts=t_ok, spread_ticks=3), now=t_ok)
    assert r_spread.triggered is False and "wide_spread" in (r_spread.block_reason or "")

    # VWAP gap < 0 or > 5.0
    r_vwap_low = engine.evaluate(_make_snapshot(ts=t_ok, vwap_deviation_pct=-0.2), now=t_ok)
    assert r_vwap_low.triggered is False and "vwap_gap_out_of_range" in (r_vwap_low.block_reason or "")
    r_vwap_high = engine.evaluate(_make_snapshot(ts=t_ok, vwap_deviation_pct=5.4), now=t_ok)
    assert r_vwap_high.triggered is False and "vwap_gap_out_of_range" in (r_vwap_high.block_reason or "")

    # Stale (> 180s) AND faded from 1m high (<= -1.0%)
    r_stale = engine.evaluate(
        _make_snapshot(ts=t_ok, detected_elapsed_sec=200.0, from_high_1m_pct=-1.2),
        now=t_ok,
    )
    assert r_stale.triggered is False and "stale_faded" in (r_stale.block_reason or "")


def test_per_symbol_cooldown_respects_preset_aggressive_vs_neutral() -> None:
    t0 = datetime(2026, 12, 23, 0, 5, 0, tzinfo=UTC)

    # Aggressive preset -> 20s cooldown
    agg_engine = TriggerEngine(StrategyConfig(preset=PersonalityPreset.AGGRESSIVE))
    agg_engine.register_symbol("005930", subscribed_at=t0)

    r1 = agg_engine.evaluate(_make_snapshot(ts=t0 + timedelta(seconds=10)), now=t0 + timedelta(seconds=10))
    assert r1.triggered is True

    # 15s later (< 20s cooldown) -> blocked
    r2 = agg_engine.evaluate(_make_snapshot(ts=t0 + timedelta(seconds=25)), now=t0 + timedelta(seconds=25))
    assert r2.triggered is False and "entry_cooldown" in (r2.block_reason or "")

    # 21s later (>= 20s cooldown) -> fires again (normal ENTRY_BREAKOUT, not fast-track)
    r3 = agg_engine.evaluate(_make_snapshot(ts=t0 + timedelta(seconds=31)), now=t0 + timedelta(seconds=31))
    assert r3.triggered is True
    assert r3.is_fast_track is False
    assert r3.event is not None and r3.event.trigger_type == TriggerType.ENTRY_BREAKOUT

    # Neutral preset -> 30s cooldown
    neu_engine = TriggerEngine(StrategyConfig(preset=PersonalityPreset.NEUTRAL))
    neu_engine.register_symbol("000660", subscribed_at=t0)
    assert neu_engine.evaluate(
        _make_snapshot(symbol="000660", ts=t0 + timedelta(seconds=10), buy_vol_ratio_10s=0.70, exec_strength_10s=160.0, ticks_per_sec_10s=3.0, tick_acceleration=1.8),
        now=t0 + timedelta(seconds=10),
    ).triggered is True
    # 25s later (< 30s neutral cooldown) -> still blocked
    r_neu_cd = neu_engine.evaluate(
        _make_snapshot(symbol="000660", ts=t0 + timedelta(seconds=35), buy_vol_ratio_10s=0.70, exec_strength_10s=160.0, ticks_per_sec_10s=3.0, tick_acceleration=1.8),
        now=t0 + timedelta(seconds=35),
    )
    assert r_neu_cd.triggered is False and "entry_cooldown" in (r_neu_cd.block_reason or "")


def test_held_position_urgent_sell_bomb_vwap_bid_drop_and_periodic_review() -> None:
    t0 = datetime(2026, 12, 23, 0, 10, 0, tzinfo=UTC)
    engine = TriggerEngine(StrategyConfig(preset=PersonalityPreset.AGGRESSIVE))
    engine.register_symbol("005930", subscribed_at=t0)

    pos = Position(
        symbol="005930",
        quantity=10,
        entry_avg_price=71_000.0,
        take_profit_pct=1.5,
        stop_loss_pct=0.8,
        trailing_stop_pct=0.5,
        high_water_mark=71_300.0,
        opened_at=t0,
    )

    # Normal healthy tick at t0 + 10s (< 20s periodic interval) -> no trigger, seeds prev_bid_total_3 = 10,000
    r_ok = engine.evaluate(
        _make_snapshot(ts=t0 + timedelta(seconds=10), bid_total_3=10_000),
        position=pos,
        now=t0 + timedelta(seconds=10),
    )
    assert r_ok.triggered is False

    # Urgent 1: sell bomb (buy_vol_ratio_10s = 0.30 <= 0.35) at t0 + 12s -> fires immediately!
    r_sell = engine.evaluate(
        _make_snapshot(ts=t0 + timedelta(seconds=12), buy_vol_ratio_10s=0.30, bid_total_3=9_000),
        position=pos,
        now=t0 + timedelta(seconds=12),
    )
    assert r_sell.triggered is True
    assert r_sell.event is not None and r_sell.event.trigger_type == TriggerType.POSITION_SELL_SURGE

    # Within 5s urgent debounce (t0 + 14s) -> suppressed
    r_deb = engine.evaluate(
        _make_snapshot(ts=t0 + timedelta(seconds=14), buy_vol_ratio_10s=0.25, bid_total_3=9_000),
        position=pos,
        now=t0 + timedelta(seconds=14),
    )
    assert r_deb.triggered is False and "urgent_debounce" in (r_deb.block_reason or "")

    # Urgent 2: after 5s debounce (t0 + 18s), top-3 bid drops >= 50% (9,000 -> 4,000 = -55.6%) -> fires POSITION_BID_DROP
    r_bid = engine.evaluate(
        _make_snapshot(ts=t0 + timedelta(seconds=18), buy_vol_ratio_10s=0.50, bid_total_3=4_000),
        position=pos,
        now=t0 + timedelta(seconds=18),
    )
    assert r_bid.triggered is True
    assert r_bid.event is not None and r_bid.event.trigger_type == TriggerType.POSITION_BID_DROP

    # Urgent 3: VWAP breakdown after 5s debounce (t0 + 24s) -> fires POSITION_VWAP_BREAK
    r_vwap = engine.evaluate(
        _make_snapshot(ts=t0 + timedelta(seconds=24), buy_vol_ratio_10s=0.50, vwap_deviation_pct=-0.15, bid_total_3=4_000),
        position=pos,
        now=t0 + timedelta(seconds=24),
    )
    assert r_vwap.triggered is True
    assert r_vwap.event is not None and r_vwap.event.trigger_type == TriggerType.POSITION_VWAP_BREAK

    # Periodic review 20s after last review (t0 + 45s) on healthy tick -> fires POSITION_PERIODIC
    r_per = engine.evaluate(
        _make_snapshot(ts=t0 + timedelta(seconds=45), buy_vol_ratio_10s=0.55, vwap_deviation_pct=0.8, bid_total_3=4_500),
        position=pos,
        now=t0 + timedelta(seconds=45),
    )
    assert r_per.triggered is True
    assert r_per.event is not None and r_per.event.trigger_type == TriggerType.POSITION_PERIODIC
