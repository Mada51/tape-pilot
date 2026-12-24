"""Unit tests for domain models including strict LLMDecision JSON schema and Position metrics."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from tape_pilot.models import (
    ActionType,
    FeatureSnapshot,
    LLMDecision,
    OrderbookFeatures,
    OrderbookLevel,
    OrderbookSnapshot,
    OrderType,
    Position,
    PriceContextFeatures,
    TradeFlowFeatures,
)


def test_llm_decision_valid_schema() -> None:
    raw = """
    {
      "action": "BUY",
      "confidence": 0.78,
      "order_type": "LIMIT",
      "limit_price": 75200,
      "allocation_pct": 0.2,
      "take_profit_pct": 1.5,
      "stop_loss_pct": 0.8,
      "reason": "호가 매수벽 지지 및 10초 체결강도 급증으로 단기 돌파 판단"
    }
    """
    decision = LLMDecision.model_validate_json(raw)
    assert decision.action == ActionType.BUY
    assert decision.order_type == OrderType.LIMIT
    assert decision.limit_price == 75200
    assert decision.allocation_pct == pytest.approx(0.2)


def test_llm_decision_rejects_extra_fields_and_invalid_limit() -> None:
    with pytest.raises(ValidationError):
        LLMDecision.model_validate(
            {
                "action": "BUY",
                "confidence": 0.8,
                "order_type": "MARKET",
                "limit_price": 0,
                "allocation_pct": 0.2,
                "take_profit_pct": 1.5,
                "stop_loss_pct": 0.8,
                "reason": "valid",
                "unexpected_extra": True,
            }
        )

    with pytest.raises(ValidationError, match="limit_price must be > 0"):
        LLMDecision(
            action=ActionType.BUY,
            confidence=0.8,
            order_type=OrderType.LIMIT,
            limit_price=0,
            allocation_pct=0.2,
            take_profit_pct=1.5,
            stop_loss_pct=0.8,
            reason="Missing limit price",
        )


def test_llm_decision_safe_hold() -> None:
    hold = LLMDecision.safe_hold("LLM timeout fallback")
    assert hold.action == ActionType.HOLD
    assert hold.confidence == 0.0
    assert hold.reason == "LLM timeout fallback"


def test_orderbook_snapshot_spread_ticks_across_krx_boundary() -> None:
    ob = OrderbookSnapshot(
        symbol="005930",
        asks=[OrderbookLevel(price=20_050, quantity=500)],
        bids=[OrderbookLevel(price=19_990, quantity=800)],
    )
    assert ob.best_ask == 20_050
    assert ob.best_bid == 19_990
    assert ob.spread_ticks == 2


def test_position_trailing_stop_high_water_mark() -> None:
    pos = Position(
        symbol="005930",
        quantity=10,
        entry_avg_price=10_000.0,
        take_profit_pct=1.5,
        stop_loss_pct=0.8,
        trailing_stop_pct=0.5,
        high_water_mark=10_000.0,
    )
    pos.update_high_water_mark(10_200.0)
    assert pos.high_water_mark == pytest.approx(10_200.0)
    pos.update_high_water_mark(10_140.0)
    assert pos.high_water_mark == pytest.approx(10_200.0)
    assert pos.unrealized_pnl_pct(10_140.0) == pytest.approx(1.4)
    assert pos.drawdown_from_peak_pct(10_140.0) == pytest.approx((60.0 / 10_200.0) * 100.0)


def test_feature_snapshot_compact_llm_payload() -> None:
    snap = FeatureSnapshot(
        symbol="005930",
        orderbook=OrderbookFeatures(best_bid=75_100, best_ask=75_200, bid_ask_ratio_5=1.85),
        trade_flow=TradeFlowFeatures(buy_vol_10s=1200, sell_vol_10s=400, exec_strength_10s=300.0),
        price_context=PriceContextFeatures(last_price=75_200, vwap=74_900.0, breakout_1m_high=True),
    )
    payload = snap.to_llm_payload()
    assert payload["symbol"] == "005930"
    assert payload["ob"]["bid_ask_ratio"] == 1.85
    assert payload["flow"]["str_10s"] == 300.0
    assert payload["price"]["brk_1m_hi"] is True
