"""Unit tests for RiskManager pre-trade gates and PositionMonitor (TP/SL/Trailing/CLOSING)."""

from __future__ import annotations

from datetime import UTC, datetime, time

import pytest

from tape_pilot.config import StrategyConfig
from tape_pilot.models import (
    ActionType,
    CloseReason,
    FeatureSnapshot,
    LLMDecision,
    OrderbookFeatures,
    OrderSide,
    OrderType,
    PersonalityPreset,
    PositionState,
    PriceContextFeatures,
    TradeDirection,
    TradeFlowFeatures,
    TradeTick,
)
from tape_pilot.risk import PositionMonitor, RiskManager


def _snapshot(
    *,
    symbol: str = "005930",
    best_bid: int = 70_000,
    best_ask: int = 70_100,
    last_price: int = 70_100,
) -> FeatureSnapshot:
    return FeatureSnapshot(
        symbol=symbol,
        orderbook=OrderbookFeatures(best_bid=best_bid, best_ask=best_ask, spread_ticks=1),
        trade_flow=TradeFlowFeatures(),
        price_context=PriceContextFeatures(last_price=last_price, vwap=69_500.0),
        detection_source="condition:TAPE_EARLY_BREAK",
    )


def _buy_decision(
    *,
    confidence: float = 0.75,
    order_type: OrderType = OrderType.MARKET,
    limit_price: int = 0,
    allocation_pct: float = 0.20,
    take_profit_pct: float = 1.5,
    stop_loss_pct: float = 0.8,
) -> LLMDecision:
    return LLMDecision(
        action=ActionType.BUY,
        confidence=confidence,
        order_type=order_type,
        limit_price=limit_price,
        allocation_pct=allocation_pct,
        take_profit_pct=take_profit_pct,
        stop_loss_pct=stop_loss_pct,
        reason="매도벽 돌파 수급 유입",
    )


def test_risk_manager_confidence_presets_allocation_clamp_and_krx_tick_rounding() -> None:
    # Conservative preset requires confidence >= 0.80
    con_rm = RiskManager(StrategyConfig(preset=PersonalityPreset.CONSERVATIVE))
    r_low = con_rm.evaluate_decision(
        decision=_buy_decision(confidence=0.75),
        snapshot=_snapshot(),
        available_cash_krw=10_000_000,
        total_equity_krw=10_000_000,
        daily_realized_pnl_krw=0.0,
        open_positions={},
        now_kst=time(9, 15),
    )
    assert r_low.approved is False
    assert "confidence_below_preset" in (r_low.reject_reason or "")

    # Aggressive preset approves 0.65, clamps allocation 0.50 -> 0.20, clamps TP/SL, rounds LIMIT to KRX tick
    agg_rm = RiskManager(StrategyConfig(preset=PersonalityPreset.AGGRESSIVE))
    r_ok = agg_rm.evaluate_decision(
        decision=_buy_decision(
            confidence=0.65,
            order_type=OrderType.LIMIT,
            limit_price=70_155,  # invalid for 50k~200k tier (100 KRW tick) -> floors to 70,100
            allocation_pct=0.50,  # exceeds 0.20 max -> clamped to 0.20 (2,000,000 KRW)
            take_profit_pct=9.0,  # clamped to 4.0
            stop_loss_pct=0.1,  # clamped to 0.4
        ),
        snapshot=_snapshot(best_ask=70_100),
        available_cash_krw=10_000_000,
        total_equity_krw=10_000_000,
        daily_realized_pnl_krw=0.0,
        open_positions={},
        now_kst=time(9, 15),
    )
    assert r_ok.approved is True
    assert r_ok.intent is not None
    assert r_ok.intent.limit_price == 70_100
    assert r_ok.intent.quantity == 2_000_000 // 70_100  # 28 shares
    assert r_ok.intent.take_profit_pct == pytest.approx(4.0)
    assert r_ok.intent.stop_loss_pct == pytest.approx(0.4)


def test_risk_manager_circuit_breaker_blocks_buy_but_allows_sell() -> None:
    strategy = StrategyConfig(preset=PersonalityPreset.AGGRESSIVE)
    rm = RiskManager(strategy)
    monitor = PositionMonitor(strategy)
    monitor.open_position(symbol="005930", quantity=10, entry_avg_price=70_000.0)

    # -5.2% daily loss trips -5.0% circuit breaker -> new BUY blocked
    r_buy = rm.evaluate_decision(
        decision=_buy_decision(confidence=0.90),
        snapshot=_snapshot(symbol="000660"),
        available_cash_krw=9_000_000,
        total_equity_krw=10_000_000,
        daily_realized_pnl_krw=-520_000.0,
        open_positions=monitor.positions,
        now_kst=time(10, 0),
    )
    assert r_buy.approved is False
    assert "daily_loss_circuit_breaker" in (r_buy.reject_reason or "")

    # SELL of existing position is STILL ALLOWED despite circuit breaker!
    sell_dec = LLMDecision(
        action=ActionType.SELL,
        confidence=0.80,
        order_type=OrderType.MARKET,
        limit_price=0,
        allocation_pct=1.0,
        take_profit_pct=1.5,
        stop_loss_pct=0.8,
        reason="매도 폭탄 선제 청산",
    )
    r_sell = rm.evaluate_decision(
        decision=sell_dec,
        snapshot=_snapshot(symbol="005930"),
        available_cash_krw=9_000_000,
        total_equity_krw=10_000_000,
        daily_realized_pnl_krw=-520_000.0,
        open_positions=monitor.positions,
        now_kst=time(15, 17),  # even past entry end window
    )
    assert r_sell.approved is True
    assert r_sell.intent is not None
    assert r_sell.intent.side == OrderSide.SELL
    assert r_sell.intent.close_reason == CloseReason.LLM_SELL


def test_risk_manager_entry_hours_duplicate_lock_max_positions_and_sub_share_reject() -> None:
    strategy = StrategyConfig(preset=PersonalityPreset.AGGRESSIVE)
    rm = RiskManager(strategy)
    monitor = PositionMonitor(strategy)

    # Outside entry hours (09:01 and 15:16)
    for bad_t in (time(9, 1), time(15, 16)):
        res = rm.evaluate_decision(
            decision=_buy_decision(),
            snapshot=_snapshot(),
            available_cash_krw=10_000_000,
            total_equity_krw=10_000_000,
            daily_realized_pnl_krw=0.0,
            open_positions={},
            now_kst=bad_t,
        )
        assert res.approved is False and "outside_entry_hours" in (res.reject_reason or "")

    # Pending buy duplicate lock
    r_dup = rm.evaluate_decision(
        decision=_buy_decision(),
        snapshot=_snapshot(symbol="005930"),
        available_cash_krw=10_000_000,
        total_equity_krw=10_000_000,
        daily_realized_pnl_krw=0.0,
        open_positions={},
        pending_buy_symbols={"A005930"},
        now_kst=time(10, 0),
    )
    assert r_dup.approved is False and "duplicate_position_or_pending_buy" in (r_dup.reject_reason or "")

    # Max 3 positions reached
    for sym in ("005930", "000660", "035420"):
        monitor.open_position(symbol=sym, quantity=5, entry_avg_price=50_000.0)
    r_max = rm.evaluate_decision(
        decision=_buy_decision(),
        snapshot=_snapshot(symbol="035720"),
        available_cash_krw=10_000_000,
        total_equity_krw=10_000_000,
        daily_realized_pnl_krw=0.0,
        open_positions=monitor.positions,
        now_kst=time(10, 0),
    )
    assert r_max.approved is False and "max_positions_reached" in (r_max.reject_reason or "")

    # < 1 share affordable
    r_qty = rm.evaluate_decision(
        decision=_buy_decision(allocation_pct=0.20),
        snapshot=_snapshot(symbol="005930", best_ask=500_000),
        available_cash_krw=300_000,
        total_equity_krw=1_000_000,
        daily_realized_pnl_krw=0.0,
        open_positions={},
        now_kst=time(10, 0),
    )
    assert r_qty.approved is False and "quantity_below_one_share" in (r_qty.reject_reason or "")


def test_position_monitor_trailing_stop_before_and_after_activation() -> None:
    strategy = StrategyConfig()  # activation=+0.6%, trailing_stop=0.5%, TP=1.5%, SL=0.8%
    monitor = PositionMonitor(strategy)
    pos = monitor.open_position(
        symbol="005930",
        quantity=10,
        entry_avg_price=10_000.0,
        take_profit_pct=2.0,
        stop_loss_pct=1.0,
    )
    t0 = datetime(2026, 12, 23, 0, 10, 0, tzinfo=UTC)

    # 1. Price rises +0.5% (10,050 < +0.6% activation) then pulls back 0.6% from peak to 9,990 (-0.1% PnL)
    # Trailing stop MUST NOT fire before activation threshold (+0.6%) is ever reached!
    assert monitor.on_tick(TradeTick(symbol="005930", price=10_050, volume=10, direction=TradeDirection.BUY, timestamp=t0)) is None
    assert pos.trailing_activated is False
    assert monitor.on_tick(TradeTick(symbol="005930", price=9_990, volume=10, direction=TradeDirection.SELL, timestamp=t0)) is None
    assert pos.state == PositionState.OPEN

    # 2. Price climbs to 10,100 (+1.0% >= +0.6% activation -> trailing stop armed!)
    assert monitor.on_tick(TradeTick(symbol="005930", price=10_100, volume=10, direction=TradeDirection.BUY, timestamp=t0)) is None
    assert pos.trailing_activated is True
    assert pos.highest_price == pytest.approx(10_100.0)

    # 3. Price drops 0.3% from peak (10,070) -> still holds (< 0.5%)
    assert monitor.on_tick(TradeTick(symbol="005930", price=10_070, volume=10, direction=TradeDirection.SELL, timestamp=t0)) is None

    # 4. Price drops 0.59% from peak (10,040 <= 10,100 * 0.995) -> TRAILING_STOP fires as MARKET!
    intent = monitor.on_tick(TradeTick(symbol="005930", price=10_040, volume=10, direction=TradeDirection.SELL, timestamp=t0))
    assert intent is not None
    assert intent.order_type == OrderType.MARKET
    assert intent.close_reason == CloseReason.TRAILING_STOP
    assert pos.state == PositionState.CLOSING


def test_position_monitor_closing_state_prevents_double_sell_and_recovers_on_revert() -> None:
    strategy = StrategyConfig()
    monitor = PositionMonitor(strategy)
    pos = monitor.open_position(
        symbol="005930",
        quantity=10,
        entry_avg_price=10_000.0,
        take_profit_pct=1.5,
        stop_loss_pct=0.8,
    )

    # Hard SL triggers at 9,910 (-0.9% <= -0.8%) -> transitions OPEN -> CLOSING
    first_exit = monitor.on_tick(TradeTick(symbol="005930", price=9_910, volume=10, direction=TradeDirection.SELL))
    assert first_exit is not None
    assert first_exit.close_reason == CloseReason.HARD_SL
    assert pos.state == PositionState.CLOSING

    # While CLOSING, further SL ticks, TP ticks, LLM_SELL, and EOD_CLOSE MUST all be blocked!
    assert monitor.on_tick(TradeTick(symbol="005930", price=9_800, volume=10, direction=TradeDirection.SELL)) is None
    assert monitor.request_close("005930", expected_price=9_800, close_reason=CloseReason.LLM_SELL) is None
    assert monitor.check_eod_force_close(now_kst=time(15, 18), latest_prices={"005930": 9_800}) == []

    # Simulate sell order rejected/cancelled -> revert CLOSING -> OPEN
    assert monitor.revert_closing("005930") is True
    assert pos.state == PositionState.OPEN

    # Now EOD 15:18 force close succeeds cleanly
    eod_intents = monitor.check_eod_force_close(now_kst=time(15, 18), latest_prices={"005930": 9_850})
    assert len(eod_intents) == 1
    assert eod_intents[0].close_reason == CloseReason.EOD_CLOSE
    assert eod_intents[0].order_type == OrderType.MARKET
    assert pos.state == PositionState.CLOSING


def test_risk_manager_blocks_pending_sell_and_fallback_buys() -> None:
    strategy = StrategyConfig(preset=PersonalityPreset.AGGRESSIVE)
    rm = RiskManager(strategy)
    monitor = PositionMonitor(strategy)
    monitor.open_position(symbol="005380", quantity=10, entry_avg_price=200_000.0)

    # Fallback detection_source BUY rejected in RiskManager defense-in-depth when allow_fallback_trading=False
    fb_snap = _snapshot(symbol="005930").model_copy(update={"detection_source": "fallback"})
    r_fb = rm.evaluate_decision(
        decision=_buy_decision(confidence=0.90),
        snapshot=fb_snap,
        available_cash_krw=10_000_000,
        total_equity_krw=10_000_000,
        daily_realized_pnl_krw=0.0,
        open_positions={},
        now_kst=time(10, 0),
    )
    assert r_fb.approved is False
    assert r_fb.reject_reason == "fallback_trading_disabled"

    # SELL rejected when symbol already has an active pending sell order
    sell_dec = LLMDecision(
        action=ActionType.SELL,
        confidence=0.85,
        order_type=OrderType.MARKET,
        limit_price=0,
        allocation_pct=1.0,
        take_profit_pct=1.5,
        stop_loss_pct=0.8,
        reason="중복 매도 차단 검증",
    )
    r_sell = rm.evaluate_decision(
        decision=sell_dec,
        snapshot=_snapshot(symbol="005380", best_bid=199_500, best_ask=199_600, last_price=199_500),
        available_cash_krw=10_000_000,
        total_equity_krw=10_000_000,
        daily_realized_pnl_krw=0.0,
        open_positions=monitor.positions,
        pending_sell_symbols={"A005380"},
        now_kst=time(10, 5),
    )
    assert r_sell.approved is False
    assert r_sell.reject_reason == "pending_sell_order_in_progress"

    # Early SELL rejected when a BUY order is still in progress for the symbol
    r_early_sell = rm.evaluate_decision(
        decision=sell_dec,
        snapshot=_snapshot(symbol="005380", best_bid=199_500, best_ask=199_600, last_price=199_500),
        available_cash_krw=10_000_000,
        total_equity_krw=10_000_000,
        daily_realized_pnl_krw=0.0,
        open_positions=monitor.positions,
        pending_buy_symbols={"A005380"},
        now_kst=time(10, 5),
    )
    assert r_early_sell.approved is False
    assert r_early_sell.reject_reason == "pending_buy_order_in_progress"

