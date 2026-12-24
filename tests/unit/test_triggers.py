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
from tape_pilot.models.order import Position, PositionState


def _make_snapshot(
    *,
    symbol: str = "005930",
    ts: datetime,
    last_price: int = 71_300,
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
    detection_source: str = "condition:TAPE_EARLY_BREAK",
    detected_elapsed_sec: float = 20.0,
    reentry_count: int = 0,
) -> FeatureSnapshot:
    return FeatureSnapshot(
        symbol=symbol,
        timestamp=ts,
        orderbook=OrderbookFeatures(
            best_bid=last_price - 100,
            best_ask=last_price,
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
            last_price=last_price,
            vwap=70_450.0,
            vwap_deviation_pct=vwap_deviation_pct,
            high_1m=max(last_price, 71_300),
            low_1m=70_800,
            day_high=max(last_price, 71_300),
            from_high_1m_pct=from_high_1m_pct,
            from_day_high_pct=0.0,
            breakout_1m_high=breakout_1m_high,
        ),
        detection_source=detection_source,
        detected_elapsed_sec=detected_elapsed_sec,
        reentry_count=reentry_count,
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
        trailing_stop_pct=0.45,
        high_water_mark=71_300.0,
        opened_at=t0,
    )

    # During min_hold_sec_for_llm_exit (45s), urgent sell / VWAP / bid drop are all suppressed
    for sec in (10, 40):
        r_grace = engine.evaluate(
            _make_snapshot(
                ts=t0 + timedelta(seconds=sec),
                last_price=70_800,
                buy_vol_ratio_10s=0.20,
                ticks_per_sec_10s=3.5,
                vwap_deviation_pct=-0.40,
                bid_total_3=10_000,
            ),
            position=pos,
            now=t0 + timedelta(seconds=sec),
        )
        assert r_grace.triggered is False
        assert "min_hold_grace" in (r_grace.block_reason or "")

    # After 45s grace (t0 + 47s): sell bomb (buy_ratio <= 0.35, tps >= 2.0, in loss at 70,800) -> fires!
    r_sell = engine.evaluate(
        _make_snapshot(
            ts=t0 + timedelta(seconds=47),
            last_price=70_800,
            buy_vol_ratio_10s=0.30,
            ticks_per_sec_10s=2.5,
            bid_total_3=9_000,
        ),
        position=pos,
        now=t0 + timedelta(seconds=47),
    )
    assert r_sell.triggered is True
    assert r_sell.event is not None and r_sell.event.trigger_type == TriggerType.POSITION_SELL_SURGE

    # Within 5s urgent debounce (t0 + 49s) -> suppressed
    r_deb = engine.evaluate(
        _make_snapshot(
            ts=t0 + timedelta(seconds=49),
            last_price=70_800,
            buy_vol_ratio_10s=0.25,
            ticks_per_sec_10s=3.0,
            bid_total_3=9_000,
        ),
        position=pos,
        now=t0 + timedelta(seconds=49),
    )
    assert r_deb.triggered is False and "urgent_debounce" in (r_deb.block_reason or "")

    # Urgent 2: after 5s debounce (t0 + 53s), top-3 bid drops >= 50% (9,000 -> 4,000 = -55.6%) -> fires POSITION_BID_DROP
    r_bid = engine.evaluate(
        _make_snapshot(
            ts=t0 + timedelta(seconds=53),
            last_price=71_100,
            buy_vol_ratio_10s=0.50,
            bid_total_3=4_000,
        ),
        position=pos,
        now=t0 + timedelta(seconds=53),
    )
    assert r_bid.triggered is True
    assert r_bid.event is not None and r_bid.event.trigger_type == TriggerType.POSITION_BID_DROP

    # Urgent 3: VWAP breakdown requires BOTH vwap_gap <= -0.30% AND unrealized_pnl <= -0.25%
    # At 70,800 (-0.282% PnL) and vwap_gap = -0.35% after 5s debounce (t0 + 59s) -> fires POSITION_VWAP_BREAK
    r_vwap = engine.evaluate(
        _make_snapshot(
            ts=t0 + timedelta(seconds=59),
            last_price=70_800,
            buy_vol_ratio_10s=0.50,
            vwap_deviation_pct=-0.35,
            bid_total_3=4_000,
        ),
        position=pos,
        now=t0 + timedelta(seconds=59),
    )
    assert r_vwap.triggered is True
    assert r_vwap.event is not None and r_vwap.event.trigger_type == TriggerType.POSITION_VWAP_BREAK

    # Periodic review 90s after last review (t0 + 150s) outside noise band (71,400 = +0.56% >= +0.50%) -> fires POSITION_PERIODIC
    r_per = engine.evaluate(
        _make_snapshot(
            ts=t0 + timedelta(seconds=150),
            last_price=71_400,
            buy_vol_ratio_10s=0.55,
            vwap_deviation_pct=0.8,
            bid_total_3=4_500,
        ),
        position=pos,
        now=t0 + timedelta(seconds=150),
    )
    assert r_per.triggered is True
    assert r_per.event is not None and r_per.event.trigger_type == TriggerType.POSITION_PERIODIC


def test_position_sell_surge_requires_tps_and_loss_or_peak_drawdown() -> None:
    t0 = datetime(2026, 12, 23, 0, 10, 0, tzinfo=UTC)
    strategy = StrategyConfig(preset=PersonalityPreset.AGGRESSIVE)
    strategy.triggers.position_review_interval_seconds = 120  # isolate urgent sell check
    engine = TriggerEngine(strategy)
    engine.register_symbol("005930", subscribed_at=t0)

    pos = Position(
        symbol="005930",
        quantity=10,
        entry_avg_price=71_000.0,
        take_profit_pct=1.5,
        stop_loss_pct=0.8,
        trailing_stop_pct=0.45,
        high_water_mark=71_500.0,
        opened_at=t0,
    )

    # 1. Low buy_ratio (0.20) in loss, BUT thin tape (tps = 1.0 < 2.0) -> NO POSITION_SELL_SURGE
    r_thin = engine.evaluate(
        _make_snapshot(
            ts=t0 + timedelta(seconds=50),
            last_price=70_800,
            buy_vol_ratio_10s=0.20,
            ticks_per_sec_10s=1.0,
        ),
        position=pos,
        now=t0 + timedelta(seconds=50),
    )
    assert r_thin.triggered is False

    # 2. Low buy_ratio (0.20) + active tape (tps = 3.0), BUT profitable at high_water_mark (71,500) -> NO SELL_SURGE
    r_high = engine.evaluate(
        _make_snapshot(
            ts=t0 + timedelta(seconds=51),
            last_price=71_500,
            buy_vol_ratio_10s=0.20,
            ticks_per_sec_10s=3.0,
        ),
        position=pos,
        now=t0 + timedelta(seconds=51),
    )
    assert r_high.triggered is False

    # 3. Low buy_ratio (0.25) + active tape (tps = 2.5) + pullback from peak >= 0.3% (71,500 -> 71,200 = -0.42%) -> FIRES!
    r_dd = engine.evaluate(
        _make_snapshot(
            ts=t0 + timedelta(seconds=52),
            last_price=71_200,
            buy_vol_ratio_10s=0.25,
            ticks_per_sec_10s=2.5,
        ),
        position=pos,
        now=t0 + timedelta(seconds=52),
    )
    assert r_dd.triggered is True
    assert r_dd.event is not None and r_dd.event.trigger_type == TriggerType.POSITION_SELL_SURGE


def test_vwap_break_and_periodic_noise_band_suppression_with_time_stop() -> None:
    """Verify POSITION_VWAP_BREAK requires clear break+loss and POSITION_PERIODIC skips noise band until time_stop_sec."""
    t0 = datetime(2026, 12, 23, 0, 10, 0, tzinfo=UTC)
    engine = TriggerEngine(StrategyConfig(preset=PersonalityPreset.AGGRESSIVE))
    engine.register_symbol("005930", subscribed_at=t0)

    pos = Position(
        symbol="005930",
        quantity=10,
        entry_avg_price=71_000.0,
        take_profit_pct=1.5,
        stop_loss_pct=0.8,
        trailing_stop_pct=0.45,
        high_water_mark=71_200.0,
        opened_at=t0,
    )

    # 1. Mild VWAP dip (-0.15% > -0.30%) even when in loss -> suppressed (NOT VWAP_BREAK)
    r_mild = engine.evaluate(
        _make_snapshot(
            ts=t0 + timedelta(seconds=50),
            last_price=70_800,  # -0.28% PnL
            buy_vol_ratio_10s=0.50,
            vwap_deviation_pct=-0.15,
        ),
        position=pos,
        now=t0 + timedelta(seconds=50),
    )
    assert r_mild.triggered is False

    # 2. Deep VWAP dip (-0.35%) BUT position is in slight profit (+0.14% > -0.25%) -> suppressed
    r_prof = engine.evaluate(
        _make_snapshot(
            ts=t0 + timedelta(seconds=51),
            last_price=71_100,  # +0.14% PnL
            buy_vol_ratio_10s=0.50,
            vwap_deviation_pct=-0.35,
        ),
        position=pos,
        now=t0 + timedelta(seconds=51),
    )
    assert r_prof.triggered is False

    # 3. Clear VWAP break (-0.35% <= -0.30%) AND loss (-0.28% <= -0.25%) -> POSITION_VWAP_BREAK fires!
    r_break = engine.evaluate(
        _make_snapshot(
            ts=t0 + timedelta(seconds=52),
            last_price=70_800,  # -0.28% PnL
            buy_vol_ratio_10s=0.50,
            vwap_deviation_pct=-0.35,
        ),
        position=pos,
        now=t0 + timedelta(seconds=52),
    )
    assert r_break.triggered is True
    assert r_break.event is not None and r_break.event.trigger_type == TriggerType.POSITION_VWAP_BREAK

    # 4. At t0 + 150s (98s >= 90s periodic interval, held=150s < 240s time stop):
    #    PnL = +0.14% is inside noise band (-0.30% < +0.14% < +0.50%) -> SKIPPED!
    r_noise = engine.evaluate(
        _make_snapshot(
            ts=t0 + timedelta(seconds=150),
            last_price=71_100,
            buy_vol_ratio_10s=0.55,
            vwap_deviation_pct=0.25,
        ),
        position=pos,
        now=t0 + timedelta(seconds=150),
    )
    assert r_noise.triggered is False
    assert "periodic_noise_band(" in (r_noise.block_reason or "")

    # 5. At t0 + 245s (held >= 240s time_stop_sec): even inside noise band (+0.14%), periodic review FIRES!
    r_time_stop = engine.evaluate(
        _make_snapshot(
            ts=t0 + timedelta(seconds=245),
            last_price=71_100,
            buy_vol_ratio_10s=0.55,
            vwap_deviation_pct=0.25,
        ),
        position=pos,
        now=t0 + timedelta(seconds=245),
    )
    assert r_time_stop.triggered is True
    assert r_time_stop.event is not None and r_time_stop.event.trigger_type == TriggerType.POSITION_PERIODIC


def test_fast_track_stricter_thresholds_lunch_blackout_and_max_daily_trades() -> None:
    """Verify fast-track momentum floor, 11:30-14:00 KST blackout (configurable), and max_daily_trades=12."""
    # 09:05 KST = 00:05 UTC
    t0 = datetime(2026, 12, 23, 0, 5, 0, tzinfo=UTC)
    strategy = StrategyConfig(preset=PersonalityPreset.AGGRESSIVE)
    engine = TriggerEngine(strategy)
    engine.register_symbol("005930", subscribed_at=t0)
    t_ready = t0 + timedelta(seconds=8)

    # 1. Tiny 1-tick bounce with vwap_gap=0.08% (< 0.15%) -> blocked
    r_low_vwap = engine.evaluate(
        _make_snapshot(ts=t_ready, vwap_deviation_pct=0.08, window_span_sec=8.0),
        now=t_ready,
    )
    assert r_low_vwap.triggered is False and "vwap_gap_out_of_range" in (r_low_vwap.block_reason or "")

    # 2. Weak fast-track momentum: buy_ratio=0.63 (< 0.65 fast-track floor) -> blocked
    r_weak_ratio = engine.evaluate(
        _make_snapshot(
            ts=t_ready,
            vwap_deviation_pct=0.40,
            buy_vol_ratio_10s=0.63,
            exec_strength_10s=150.0,
            window_span_sec=8.0,
        ),
        now=t_ready,
    )
    assert r_weak_ratio.triggered is False and "low_buy_ratio_10s" in (r_weak_ratio.block_reason or "")

    # Weak fast-track exec_strength=132 (< 140 fast-track floor, no surge diff) -> blocked
    r_weak_str = engine.evaluate(
        _make_snapshot(
            ts=t_ready,
            vwap_deviation_pct=0.40,
            buy_vol_ratio_10s=0.68,
            exec_strength_10s=132.0,
            exec_strength_diff_10s=0.0,
            window_span_sec=8.0,
        ),
        now=t_ready,
    )
    assert r_weak_str.triggered is False and "weak_exec_strength" in (r_weak_str.block_reason or "")

    # 3. Lunch blackout window (12:00 KST = 03:00 UTC) -> blocked
    t_lunch = datetime(2026, 12, 23, 3, 0, 0, tzinfo=UTC)
    engine.register_symbol("000660", subscribed_at=t_lunch - timedelta(seconds=10))
    r_lunch = engine.evaluate(
        _make_snapshot(symbol="000660", ts=t_lunch, window_span_sec=10.0),
        now=t_lunch,
    )
    assert r_lunch.triggered is False and "entry_blackout_window" in (r_lunch.block_reason or "")

    # After 14:00 KST (05:05 UTC) -> allowed
    t_after_lunch = datetime(2026, 12, 23, 5, 5, 0, tzinfo=UTC)
    r_after = engine.evaluate(
        _make_snapshot(symbol="000660", ts=t_after_lunch, window_span_sec=10.0),
        now=t_after_lunch,
    )
    assert r_after.triggered is True

    # Disabling entry_blackout_windows allows 12:00 KST entries
    strategy_no_bo = StrategyConfig(preset=PersonalityPreset.AGGRESSIVE)
    strategy_no_bo.risk.entry_blackout_windows = []
    engine_no_bo = TriggerEngine(strategy_no_bo)
    engine_no_bo.register_symbol("000660", subscribed_at=t_lunch - timedelta(seconds=10))
    assert engine_no_bo.evaluate(
        _make_snapshot(symbol="000660", ts=t_lunch, window_span_sec=10.0),
        now=t_lunch,
    ).triggered is True

    # 4. Daily max trades cap (default 12) blocks 13th entry
    engine.set_daily_entry_count(12)
    engine.register_symbol("035420", subscribed_at=t0)
    r_cap = engine.evaluate(
        _make_snapshot(symbol="035420", ts=t_ready, window_span_sec=8.0),
        now=t_ready,
    )
    assert r_cap.triggered is False and "max_daily_trades_reached" in (r_cap.block_reason or "")


def test_closing_position_and_pending_sell_block_all_llm_triggers() -> None:
    t0 = datetime(2026, 12, 23, 0, 10, 0, tzinfo=UTC)
    engine = TriggerEngine(StrategyConfig(preset=PersonalityPreset.AGGRESSIVE))
    engine.register_symbol("005930", subscribed_at=t0)

    closing_pos = Position(
        symbol="005930",
        quantity=10,
        entry_avg_price=71_000.0,
        take_profit_pct=1.5,
        stop_loss_pct=0.8,
        high_water_mark=71_300.0,
        state=PositionState.CLOSING,
        opened_at=t0,
    )
    t_after = t0 + timedelta(seconds=30)

    r_closing = engine.evaluate(
        _make_snapshot(ts=t_after, last_price=70_500, buy_vol_ratio_10s=0.10, ticks_per_sec_10s=5.0),
        position=closing_pos,
        now=t_after,
    )
    assert r_closing.triggered is False
    assert "position_not_open" in (r_closing.block_reason or "")

    r_pending = engine.evaluate(
        _make_snapshot(ts=t_after, last_price=71_300),
        position=None,
        has_pending_sell=True,
        now=t_after,
    )
    assert r_pending.triggered is False
    assert r_pending.block_reason == "pending_sell_order_in_progress"

    r_pending_buy = engine.evaluate(
        _make_snapshot(ts=t_after, last_price=70_500, buy_vol_ratio_10s=0.10, ticks_per_sec_10s=5.0),
        position=closing_pos.model_copy(update={"state": PositionState.OPEN}),
        has_pending_buy=True,
        now=t_after,
    )
    assert r_pending_buy.triggered is False
    assert r_pending_buy.block_reason == "pending_buy_order_in_progress"


def test_post_exit_cooldown_reentry_count_and_max_reentries_cap() -> None:
    t0 = datetime(2026, 12, 23, 0, 10, 0, tzinfo=UTC)
    strategy = StrategyConfig(preset=PersonalityPreset.AGGRESSIVE)
    assert strategy.triggers.post_exit_cooldown_sec == 180.0
    assert strategy.triggers.max_reentries_per_symbol == 2

    engine = TriggerEngine(strategy)
    engine.register_symbol("005380", subscribed_at=t0)

    # Initial entry (#0) -> open -> exit #1 at t0 + 30s
    r0 = engine.evaluate(_make_snapshot(symbol="005380", ts=t0 + timedelta(seconds=10)), now=t0 + timedelta(seconds=10))
    assert r0.triggered is True and r0.event is not None and r0.event.snapshot.reentry_count == 0
    engine.record_position_opened("005380", opened_at=t0 + timedelta(seconds=10))
    engine.record_position_closed("005380", closed_at=t0 + timedelta(seconds=30))
    assert engine.get_trade_reentry_count("005380") == 1

    # Watchlist churn (unregister/register) MUST NOT wipe trade history or post-exit cooldown!
    engine.unregister_symbol("005380")
    engine.register_symbol("005380", subscribed_at=t0 + timedelta(seconds=40))

    # Within 180s post-exit cooldown (t0 + 120s = 90s after exit) -> BLOCKED
    r_cd = engine.evaluate(_make_snapshot(symbol="005380", ts=t0 + timedelta(seconds=120)), now=t0 + timedelta(seconds=120))
    assert r_cd.triggered is False
    assert "post_exit_cooldown" in (r_cd.block_reason or "")

    # After 180s cooldown (t0 + 215s = 185s after exit) -> Re-entry #1 allowed with reentry_count=1!
    t_re1 = t0 + timedelta(seconds=215)
    r1 = engine.evaluate(_make_snapshot(symbol="005380", ts=t_re1), now=t_re1)
    assert r1.triggered is True and r1.event is not None
    assert r1.event.snapshot.reentry_count == 1
    engine.record_position_opened("005380", opened_at=t_re1)
    engine.record_position_closed("005380", closed_at=t_re1 + timedelta(seconds=30))
    assert engine.get_trade_reentry_count("005380") == 2

    # After 2nd cooldown -> Re-entry #2 allowed with reentry_count=2!
    t_re2 = t_re1 + timedelta(seconds=220)
    r2 = engine.evaluate(_make_snapshot(symbol="005380", ts=t_re2), now=t_re2)
    assert r2.triggered is True and r2.event is not None
    assert r2.event.snapshot.reentry_count == 2
    engine.record_position_opened("005380", opened_at=t_re2)
    engine.record_position_closed("005380", closed_at=t_re2 + timedelta(seconds=30))

    # After 3rd exit (already used 2 re-entries), even after 180s cooldown -> BLOCKED by max_reentries_reached!
    t_re3 = t_re2 + timedelta(seconds=250)
    r3 = engine.evaluate(_make_snapshot(symbol="005380", ts=t_re3), now=t_re3)
    assert r3.triggered is False
    assert "max_reentries_reached" in (r3.block_reason or "")


def test_fallback_watchlist_trading_blocked_unless_explicitly_enabled() -> None:
    t0 = datetime(2026, 12, 23, 0, 10, 0, tzinfo=UTC)
    strategy = StrategyConfig(preset=PersonalityPreset.AGGRESSIVE)
    assert strategy.screener.allow_fallback_trading is False

    engine = TriggerEngine(strategy)
    engine.register_symbol("005380", subscribed_at=t0)
    snap = _make_snapshot(
        symbol="005380",
        ts=t0 + timedelta(seconds=10),
        detection_source="fallback",
    )
    res = engine.evaluate(snap, now=t0 + timedelta(seconds=10))
    assert res.triggered is False
    assert "fallback_trading_disabled" in (res.block_reason or "")

    # When explicitly enabled in config, fallback symbol can trigger normally
    strategy_allow = StrategyConfig(preset=PersonalityPreset.AGGRESSIVE)
    strategy_allow.screener.allow_fallback_trading = True
    engine_allow = TriggerEngine(strategy_allow)
    engine_allow.register_symbol("005380", subscribed_at=t0)
    res_allow = engine_allow.evaluate(snap, now=t0 + timedelta(seconds=10))
    assert res_allow.triggered is True
