"""Unit and regression tests for PR #6: 1m/3m candles, market regime gate, program supply,
compressed 3-line LLM context, replay REGIME/SUPPLY round-trip, and SQLite telemetry migration.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from typing import Any

import pytest

from tape_pilot.config import (
    AppSettings,
    BotMode,
    LLMProviderType,
    MarketDataConfig,
    MarketRegimeConfig,
    ProgramSupplyConfig,
    StrategyConfig,
)
from tape_pilot.llm_agent.agent import LLMDecisionAgent
from tape_pilot.llm_agent.client import LLMResult, LLMTokenUsage, MockLLMClient
from tape_pilot.llm_agent.prompts import (
    build_llm_user_prompt,
    format_multifactor_summary,
    serialize_decision_context,
    serialize_multifactor_context,
)
from tape_pilot.llm_agent.triggers import TriggerEngine
from tape_pilot.main import TradingOrchestrator
from tape_pilot.market_data.candles import SymbolCandleAggregator
from tape_pilot.market_data.features import MarketDataEngine
from tape_pilot.market_data.recorder import TickRecorder
from tape_pilot.market_data.regime import MarketRegimeTracker
from tape_pilot.market_data.supply import ProgramSupplyCache
from tape_pilot.models.decision import ActionType, LLMDecision, OrderType, TriggerType
from tape_pilot.models.market import (
    CandleFeatures,
    FeatureSnapshot,
    MarketRegimeSnapshot,
    MarketRegimeState,
    OrderbookFeatures,
    OrderbookLevel,
    OrderbookSnapshot,
    PriceContextFeatures,
    ProgramSupplySnapshot,
    SupplyStatus,
    TradeDirection,
    TradeFlowFeatures,
    TradeTick,
)
from tape_pilot.models.order import Position, PositionState
from tape_pilot.replay.feed import REPLAY_EVENT_REGIME, REPLAY_EVENT_SUPPLY, ReplayFeed
from tape_pilot.risk.manager import RiskManager
from tape_pilot.storage.database import Database
from tape_pilot.storage.repository import TradeRepository


def _make_breakout_snapshot(
    *,
    symbol: str = "005930",
    now: datetime | None = None,
    candles: CandleFeatures | None = None,
    regime: MarketRegimeSnapshot | None = None,
    supply: ProgramSupplySnapshot | None = None,
) -> FeatureSnapshot:
    ts = now or datetime(2026, 3, 2, 0, 10, 0, tzinfo=UTC)  # 09:10 KST
    return FeatureSnapshot(
        symbol=symbol,
        timestamp=ts,
        orderbook=OrderbookFeatures(
            best_bid=71_100,
            best_ask=71_200,
            bid_total_3=1_500,
            ask_total_3=2_000,
            bid_total_5=2_500,
            ask_total_5=3_000,
            bid_ask_ratio_5=0.83,
            imbalance_5=-0.09,
            spread_ticks=1,
        ),
        trade_flow=TradeFlowFeatures(
            tick_count_10s=25,
            tick_count_1m=80,
            buy_vol_10s=2_000,
            sell_vol_10s=500,
            buy_vol_1m=5_000,
            sell_vol_1m=2_000,
            buy_vol_ratio_10s=0.80,
            buy_vol_ratio_1m=0.71,
            exec_strength_10s=185.0,
            exec_strength_1m=140.0,
            exec_strength_delta=20.0,
            exec_strength_diff_10s=45.0,
            ticks_per_sec_10s=3.5,
            ticks_per_sec_1m=1.5,
            tick_acceleration=2.3,
            window_span_sec=65.0,
        ),
        price_context=PriceContextFeatures(
            last_price=71_200,
            vwap=70_500.0,
            vwap_deviation_pct=0.99,
            change_pct=3.5,
            high_1m=71_200,
            low_1m=70_600,
            high_5m=71_200,
            low_5m=70_400,
            day_high=71_200,
            day_low=70_000,
            from_high_1m_pct=0.0,
            from_day_high_pct=0.0,
            breakout_1m_high=True,
        ),
        candles=candles or CandleFeatures(),
        market_regime=regime,
        program_supply=supply,
        detection_source="condition:TAPE_EARLY_BREAK",
        detected_elapsed_sec=15.0,
        reentry_count=0,
    )


# ---------------------------------------------------------------------------
# 1. Local 0ms 1m / 3m Candle Aggregator
# ---------------------------------------------------------------------------


def test_candle_aggregator_warmup_is_neutral_and_never_fabricates_values() -> None:
    agg = SymbolCandleAggregator("005930")
    base = datetime(2026, 3, 2, 0, 5, 10, tzinfo=UTC)

    agg.add_trade(
        TradeTick(
            symbol="005930",
            price=71_000,
            volume=100,
            direction=TradeDirection.BUY,
            timestamp=base,
        )
    )
    feats = agg.compute_features(last_price=71_000)
    assert feats.bars_1m_count == 1
    assert feats.bars_3m_count == 1
    assert len(agg.bars_1m) == 0
    assert len(agg.bars_3m) == 0
    assert feats.ema5_3m is None
    assert feats.ema20_3m is None
    assert feats.is_3m_uptrend is None
    assert feats.trend_3m_label == "NEUTRAL"
    assert feats.dist_from_3m_high_pct is None
    assert feats.last_1m_upper_wick_ratio is None
    assert feats.last_1m_body_pct is None


def test_candle_aggregator_1m_wick_body_and_3m_ema_uptrend_and_high_dist() -> None:
    agg = SymbolCandleAggregator("005930")
    start = datetime(2026, 3, 2, 0, 0, 5, tzinfo=UTC)

    # Feed 21 completed 3-minute rising bars (63 minutes) + 1 current bar
    for bar_idx in range(22):
        bar_ts = start + timedelta(minutes=bar_idx * 3)
        base_px = 70_000 + bar_idx * 200
        # Three 1-minute sub-ticks inside each 3m bar
        agg.add_trade(
            TradeTick(
                symbol="005930",
                price=base_px,
                volume=100,
                direction=TradeDirection.BUY,
                timestamp=bar_ts,
            )
        )
        agg.add_trade(
            TradeTick(
                symbol="005930",
                price=base_px + 100,
                volume=120,
                direction=TradeDirection.BUY,
                timestamp=bar_ts + timedelta(minutes=1, seconds=10),
            )
        )

    feats = agg.compute_features(last_price=74_500)
    assert feats.bars_3m_count >= 21
    assert feats.ema5_3m is not None and feats.ema20_3m is not None
    assert feats.ema5_3m > feats.ema20_3m
    assert feats.is_3m_uptrend is True
    assert feats.trend_3m_label == "UPTREND"
    assert feats.recent_3m_high is not None and feats.recent_3m_high > 0
    assert feats.dist_from_3m_high_pct is not None

    # Now create a completed 1m bar with a long upper wick (O=74500, H=75500, L=74500, C=74600 -> wick=900/1000=0.90)
    wick_ts = start + timedelta(minutes=70)
    for offset, px in ((0, 74_500), (15, 75_500), (45, 74_600)):
        agg.add_trade(
            TradeTick(
                symbol="005930",
                price=px,
                volume=50,
                direction=TradeDirection.SELL,
                timestamp=wick_ts + timedelta(seconds=offset),
            )
        )
    # Roll into next 1m bucket to close the wick bar
    agg.add_trade(
        TradeTick(
            symbol="005930",
            price=74_600,
            volume=10,
            direction=TradeDirection.BUY,
            timestamp=wick_ts + timedelta(minutes=1, seconds=2),
        )
    )
    feats_wick = agg.compute_features(last_price=74_600)
    assert feats_wick.last_1m_upper_wick_ratio == pytest.approx(0.9, abs=0.01)

    # Create a sharp bearish 1m candle (-1.5% body: O=75000, C=73875)
    bear_ts = wick_ts + timedelta(minutes=2)
    agg.add_trade(
        TradeTick(
            symbol="005930",
            price=75_000,
            volume=100,
            direction=TradeDirection.SELL,
            timestamp=bear_ts,
        )
    )
    agg.add_trade(
        TradeTick(
            symbol="005930",
            price=73_800,
            volume=100,
            direction=TradeDirection.SELL,
            timestamp=bear_ts + timedelta(seconds=40),
        )
    )
    agg.add_trade(
        TradeTick(
            symbol="005930",
            price=73_800,
            volume=10,
            direction=TradeDirection.SELL,
            timestamp=bear_ts + timedelta(minutes=1, seconds=1),
        )
    )
    feats_bear = agg.compute_features(last_price=73_800)
    assert feats_bear.last_1m_body_pct is not None
    assert feats_bear.last_1m_body_pct <= -1.5


# ---------------------------------------------------------------------------
# 2. Market Regime Gate (ka20001 -> ka10001 fallback, RISK_OFF gate, fail-open)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_market_regime_ka20001_bootstrap_and_risk_off_classification() -> None:
    class _FakeRest:
        async def get_sector_index(self, *, mrkt_tp: str, inds_cd: str) -> dict[str, Any]:
            assert mrkt_tp == "2" and inds_cd == "201"
            return {
                "cur_prc": "-350.00",
                "flu_rt": "-0.60",
                "inds_cur_prc_tm": [
                    {"tm_n": "093500", "cur_prc_n": "-350.00"},
                    {"tm_n": "093000", "cur_prc_n": "-351.20"},  # -0.34% drop over 5m -> RISK_OFF
                ],
            }

    tracker = MarketRegimeTracker(MarketRegimeConfig(), rest_client=_FakeRest())
    now = datetime(2026, 3, 2, 0, 35, 0, tzinfo=UTC)
    snap = await tracker.poll_once(now=now)
    assert snap.regime == MarketRegimeState.RISK_OFF
    assert snap.source == "ka20001:201"
    assert snap.regime_5m_change_pct is not None
    assert snap.regime_5m_change_pct <= -0.25

    # Stale snapshot fails open to NEUTRAL so outdated data never locks out entries
    stale = tracker.get_current(now=now + timedelta(seconds=120))
    assert stale.regime == MarketRegimeState.NEUTRAL
    assert stale.is_stale is True


@pytest.mark.asyncio
async def test_market_regime_falls_back_to_kodex200_and_fails_open_with_single_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _ProxyFallbackRest:
        def __init__(self, fail_proxy: bool = False) -> None:
            self.fail_proxy = fail_proxy
            self.proxy_calls = 0

        async def get_sector_index(self, **_: Any) -> dict[str, Any]:
            raise RuntimeError("ka20001 unsupported on mock")

        async def get_stock_basic_info(self, *, symbol: str) -> dict[str, Any]:
            self.proxy_calls += 1
            if self.fail_proxy:
                raise RuntimeError("ka10001 error")
            return {"stk_cd": symbol, "cur_prc": "+36500", "flu_rt": "+0.80"}

    # Fallback succeeds via KODEX200 069500
    rest_ok = _ProxyFallbackRest(fail_proxy=False)
    tracker = MarketRegimeTracker(MarketRegimeConfig(), rest_client=rest_ok)
    now = datetime(2026, 3, 2, 0, 30, 0, tzinfo=UTC)
    snap = await tracker.poll_once(now=now)
    assert snap.source == "ka10001:069500"
    assert snap.regime == MarketRegimeState.RISK_ON
    assert rest_ok.proxy_calls == 1

    # Both APIs fail -> fail-open NEUTRAL and log WARNING only once across repeated polls
    rest_fail = _ProxyFallbackRest(fail_proxy=True)
    tracker_fail = MarketRegimeTracker(MarketRegimeConfig(), rest_client=rest_fail)
    with caplog.at_level(logging.WARNING, logger="tape_pilot.market_data.regime"):
        s1 = await tracker_fail.poll_once(now=now)
        s2 = await tracker_fail.poll_once(now=now + timedelta(seconds=15))
    assert s1.regime == MarketRegimeState.NEUTRAL
    assert s2.regime == MarketRegimeState.NEUTRAL
    fail_open_warnings = [
        r for r in caplog.records if "failing open to NEUTRAL" in r.getMessage()
    ]
    assert len(fail_open_warnings) == 1


def test_risk_off_blocks_new_buy_in_trigger_and_risk_manager_but_allows_sell() -> None:
    strategy = StrategyConfig()
    trigger = TriggerEngine(strategy)
    risk = RiskManager(strategy)
    now = datetime(2026, 3, 2, 0, 20, 0, tzinfo=UTC)  # 09:20 KST
    now_kst = time(9, 20)

    risk_off = MarketRegimeSnapshot(
        regime=MarketRegimeState.RISK_OFF,
        source="ka20001:201",
        index_value=350.0,
        regime_5m_change_pct=-0.42,
        regime_day_change_pct=-0.80,
        updated_at=now,
    )
    snap = _make_breakout_snapshot(now=now, regime=risk_off)

    # 1. Stage-1 Trigger blocks NEW entry on RISK_OFF
    trig_eval = trigger.evaluate(snap, now=now, now_kst=now_kst)
    assert trig_eval.triggered is False
    assert trig_eval.block_reason is not None
    assert trig_eval.block_reason.startswith("market_regime_risk_off")

    # 2. RiskManager defense-in-depth also blocks BUY on RISK_OFF
    buy_dec = LLMDecision(
        action=ActionType.BUY,
        confidence=0.90,
        order_type=OrderType.MARKET,
        limit_price=0,
        allocation_pct=0.20,
        take_profit_pct=1.5,
        stop_loss_pct=0.8,
        reason="강한 매수 돌파",
    )
    buy_res = risk.evaluate_decision(
        decision=buy_dec,
        snapshot=snap,
        available_cash_krw=10_000_000,
        total_equity_krw=10_000_000,
        daily_realized_pnl_krw=0.0,
        open_positions={},
        now=now,
        now_kst=now_kst,
    )
    assert buy_res.approved is False
    assert buy_res.reject_reason is not None
    assert buy_res.reject_reason.startswith("market_regime_risk_off")

    # 3. Held position SELL exit is STILL allowed even under RISK_OFF!
    held_pos = Position(
        symbol="005930",
        quantity=10,
        entry_avg_price=71_500.0,
        high_water_mark=71_500.0,
        take_profit_pct=1.5,
        stop_loss_pct=0.8,
        opened_at=now - timedelta(seconds=60),
        state=PositionState.OPEN,
    )
    sell_snap = snap.model_copy(
        update={
            "trade_flow": snap.trade_flow.model_copy(
                update={"buy_vol_ratio_10s": 0.25, "ticks_per_sec_10s": 4.0}
            )
        }
    )
    held_trig = trigger.evaluate(sell_snap, position=held_pos, now=now, now_kst=now_kst)
    assert held_trig.triggered is True
    assert held_trig.event is not None
    assert held_trig.event.trigger_type == TriggerType.POSITION_SELL_SURGE

    sell_dec = LLMDecision(
        action=ActionType.SELL,
        confidence=0.85,
        order_type=OrderType.MARKET,
        limit_price=0,
        allocation_pct=0.0,
        take_profit_pct=1.5,
        stop_loss_pct=0.8,
        reason="매도 폭탄 청산",
    )
    sell_res = risk.evaluate_decision(
        decision=sell_dec,
        snapshot=sell_snap,
        available_cash_krw=5_000_000,
        total_equity_krw=10_000_000,
        daily_realized_pnl_krw=0.0,
        open_positions={"005930": held_pos},
        trigger_type=TriggerType.POSITION_SELL_SURGE,
        now=now,
        now_kst=now_kst,
    )
    assert sell_res.approved is True
    assert sell_res.intent is not None


# ---------------------------------------------------------------------------
# 3. Program Supply Cache (ka90008 -> ka90004 fallback, surge block, fail-open)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_program_supply_ka90008_parsing_and_stage1_net_sell_surge_gate() -> None:
    class _FakeSupplyRest:
        async def get_symbol_program_trend(
            self, *, symbol: str, date: str, amt_qty_tp: str = "1"
        ) -> dict[str, Any]:
            assert symbol == "005930" and amt_qty_tp == "1"
            return {
                "stk_tm_prm_trde_trnsn": [
                    {"tm": "093500", "prm_netprps_amt": "-2000"},  # -20억 KRW
                    {"tm": "093000", "prm_netprps_amt": "-500"},   # -5억 KRW -> 5m delta = -15억
                ]
            }

        async def get_sector_program_flow(self, *, symbol: str) -> dict[str, Any]:
            return {
                "dfrt_trst_netprps_amt": "-200",
                "ndiffpro_trst_netprps_amt": "-1800",
            }

    cache = ProgramSupplyCache(
        ProgramSupplyConfig(fetch_sector_program_detail=True),
        rest_client=_FakeSupplyRest(),
    )
    now = datetime(2026, 3, 2, 0, 35, 0, tzinfo=UTC)
    res = await cache.poll_symbols(["A005930"], now=now)
    snap = res["005930"]
    assert snap.status == SupplyStatus.AVAILABLE
    assert snap.program_net_buy_krw == -2_000_000_000
    assert snap.non_arb_net_buy_krw == -1_800_000_000
    assert snap.arb_net_buy_krw == -200_000_000
    assert snap.program_delta_5m_krw == -1_500_000_000

    # Stage-1 TriggerEngine blocks entry on -15억 <= -10억 surge
    trigger = TriggerEngine(StrategyConfig())
    feat = _make_breakout_snapshot(now=now, supply=snap)
    ev = trigger.evaluate(feat, now=now, now_kst=time(9, 35))
    assert ev.triggered is False
    assert ev.block_reason is not None
    assert ev.block_reason.startswith("program_net_sell_surge")


@pytest.mark.asyncio
async def test_program_supply_ka90004_fallback_and_unknown_fail_open(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _FallbackSupplyRest:
        def __init__(self, fail_all: bool = False) -> None:
            self.fail_all = fail_all

        async def get_symbol_program_trend(self, **_: Any) -> dict[str, Any]:
            raise RuntimeError("ka90008 unsupported")

        async def get_program_trading_status(self, *, date: str, mrkt_tp: str, **_: Any) -> dict[str, Any]:
            if self.fail_all:
                raise RuntimeError("ka90004 unsupported")
            if mrkt_tp == "P00101":
                return {"stk_prm_trde_prst": [{"stk_cd": "A005930", "netprps_prica": "+1200"}]}
            return {"stk_prm_trde_prst": []}

    now = datetime(2026, 3, 2, 0, 30, 0, tzinfo=UTC)
    cache_fb = ProgramSupplyCache(ProgramSupplyConfig(), rest_client=_FallbackSupplyRest(fail_all=False))
    res_fb = await cache_fb.poll_symbols(["005930"], now=now)
    assert res_fb["005930"].status == SupplyStatus.AVAILABLE
    assert res_fb["005930"].source == "ka90004:P00101"
    assert res_fb["005930"].program_net_buy_krw == 1_200_000_000

    # Complete API failure -> UNKNOWN fail-open, does NOT block Stage-1 entry
    cache_err = ProgramSupplyCache(ProgramSupplyConfig(), rest_client=_FallbackSupplyRest(fail_all=True))
    with caplog.at_level(logging.WARNING, logger="tape_pilot.market_data.supply"):
        res_err = await cache_err.poll_symbols(["005930"], now=now)
    assert res_err["005930"].status == SupplyStatus.UNKNOWN

    trigger = TriggerEngine(StrategyConfig())
    feat = _make_breakout_snapshot(now=now, supply=res_err["005930"])
    ev = trigger.evaluate(feat, now=now, now_kst=time(9, 30))
    assert ev.triggered is True


def test_trigger_blocks_long_1m_upper_wick_and_bearish_1m_body() -> None:
    trigger = TriggerEngine(StrategyConfig())
    now = datetime(2026, 3, 2, 0, 20, 0, tzinfo=UTC)

    wick_snap = _make_breakout_snapshot(
        now=now,
        candles=CandleFeatures(bars_1m_count=2, last_1m_upper_wick_ratio=0.75, last_1m_body_pct=0.1),
    )
    ev_wick = trigger.evaluate(wick_snap, now=now, now_kst=time(9, 20))
    assert ev_wick.triggered is False
    assert ev_wick.block_reason is not None
    assert ev_wick.block_reason.startswith("last_1m_upper_wick")

    bear_snap = _make_breakout_snapshot(
        now=now,
        candles=CandleFeatures(bars_1m_count=2, last_1m_upper_wick_ratio=0.1, last_1m_body_pct=-1.1),
    )
    ev_bear = trigger.evaluate(bear_snap, now=now, now_kst=time(9, 20))
    assert ev_bear.triggered is False
    assert ev_bear.block_reason is not None
    assert ev_bear.block_reason.startswith("last_1m_bearish_body")


# ---------------------------------------------------------------------------
# 4. Compressed 3-Line Stage-2 LLM Context Injection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_llm_user_prompt_injects_exact_3_summary_lines_and_mock_decodes() -> None:
    now = datetime(2026, 3, 2, 0, 20, 0, tzinfo=UTC)
    snap = _make_breakout_snapshot(
        now=now,
        candles=CandleFeatures(
            bars_1m_count=12,
            bars_3m_count=21,
            ema5_3m=71_100.0,
            ema20_3m=70_600.0,
            is_3m_uptrend=True,
            trend_3m_label="UPTREND",
            recent_3m_high=71_300,
            dist_from_3m_high_pct=-0.14,
            last_1m_upper_wick_ratio=0.22,
            last_1m_body_pct=0.45,
        ),
        regime=MarketRegimeSnapshot(
            regime=MarketRegimeState.RISK_ON,
            source="ka20001:201",
            index_value=355.0,
            regime_5m_change_pct=0.31,
            regime_day_change_pct=0.82,
            updated_at=now,
        ),
        supply=ProgramSupplySnapshot(
            symbol="005930",
            status=SupplyStatus.AVAILABLE,
            source="ka90008",
            program_net_buy_krw=2_500_000_000,
            non_arb_net_buy_krw=1_900_000_000,
            program_delta_5m_krw=600_000_000,
            updated_at=now,
        ),
    )

    summary = format_multifactor_summary(snap)
    summary_lines = summary.splitlines()
    assert len(summary_lines) == 3
    assert summary_lines[0].startswith("[분봉]") and "정배열" in summary_lines[0]
    assert summary_lines[1].startswith("[장세]") and "RISK_ON" in summary_lines[1]
    assert summary_lines[2].startswith("[수급]") and "+25.0억" in summary_lines[2] and "+6.0억" in summary_lines[2]

    # serialize_decision_context retains exact 10 compact keys
    ctx_dict = serialize_decision_context(snap, available_cash_krw=10_000_000, now=now)
    assert set(ctx_dict.keys()) == {
        "sym",
        "src",
        "elapsed_s",
        "reentry",
        "trg",
        "px",
        "ob",
        "flow",
        "pos",
        "cash_krw",
    }

    prompt = build_llm_user_prompt(snap, available_cash_krw=10_000_000, now=now)
    lines = prompt.splitlines()
    assert len(lines) == 4
    assert json.loads(lines[0])["sym"] == "005930"

    # LLMDecisionAgent with MockLLMClient parses first JSON line cleanly and preserves multifactor_context
    mock_client = MockLLMClient()
    agent = LLMDecisionAgent(strategy=StrategyConfig(), provider=mock_client)
    eval_res = await agent.evaluate(snap, available_cash_krw=10_000_000, now=now, now_kst=time(9, 20))
    assert eval_res.trigger.triggered is True
    assert eval_res.llm_result is not None
    assert eval_res.llm_result.decision.action == ActionType.BUY
    assert eval_res.multifactor_context is not None
    assert eval_res.multifactor_context["market_regime"]["regime"] == "RISK_ON"
    assert eval_res.multifactor_context["program_supply"]["program_delta_5m_krw"] == 600_000_000
    assert mock_client.last_user_payload is not None
    assert "[분봉]" in mock_client.last_user_payload
    assert "[장세]" in mock_client.last_user_payload
    assert "[수급]" in mock_client.last_user_payload


# ---------------------------------------------------------------------------
# 5. TickRecorder + ReplayFeed REGIME / SUPPLY Round-Trip & Orchestrator E2E
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_replay_jsonl_roundtrip_reproduces_regime_risk_off_and_supply_telemetry(
    tmp_path: Path,
) -> None:
    jsonl_path = tmp_path / "multifactor_replay.jsonl"
    base = datetime(2026, 3, 2, 0, 10, 0, tzinfo=UTC)  # 09:10 KST

    # Record REGIME (RISK_OFF) + SUPPLY + 02 condition + 0D + 0B ticks
    with TickRecorder(output_path=jsonl_path) as rec:
        rec.record_regime(
            MarketRegimeSnapshot(
                regime=MarketRegimeState.RISK_OFF,
                source="ka20001:201",
                index_value=348.5,
                regime_5m_change_pct=-0.40,
                regime_day_change_pct=-0.90,
                updated_at=base,
            )
        )
        rec.record_supply(
            ProgramSupplySnapshot(
                symbol="005930",
                status=SupplyStatus.AVAILABLE,
                source="ka90008",
                program_net_buy_krw=500_000_000,
                non_arb_net_buy_krw=400_000_000,
                program_delta_5m_krw=100_000_000,
                updated_at=base + timedelta(seconds=1),
            )
        )
        # Condition insert
        rec._write_record(
            {
                "ts": (base + timedelta(seconds=1)).isoformat(),
                "type": "02",
                "item": "005930",
                "action": "I",
                "condition_name": "TAPE_EARLY_BREAK",
                "seq": "101",
            }
        )
        rec.record_orderbook(
            OrderbookSnapshot(
                symbol="005930",
                asks=[OrderbookLevel(price=71_200, quantity=500)],
                bids=[OrderbookLevel(price=71_100, quantity=400)],
                total_ask_qty=500,
                total_bid_qty=400,
                timestamp=base + timedelta(seconds=2),
            )
        )
        # Strong breakout ticks after 5s warmup (would normally trigger BUY if not RISK_OFF)
        for i in range(10):
            rec.record_trade(
                TradeTick(
                    symbol="005930",
                    price=71_100 + (100 if i >= 6 else 0),
                    volume=200,
                    direction=TradeDirection.BUY,
                    cum_volume=100_000 + i * 200,
                    cum_trading_value=7_050_000_000 + i * 14_240_000,
                    exec_strength=175.0,
                    session_open=70_500,
                    session_high=71_200,
                    timestamp=base + timedelta(seconds=2 + i),
                )
            )

    # Verify ReplayFeed parses REGIME & SUPPLY items
    feed = ReplayFeed.from_jsonl(jsonl_path, speed=0.0)
    kinds = [item.kind for item in feed.items]
    assert REPLAY_EVENT_REGIME in kinds
    assert REPLAY_EVENT_SUPPLY in kinds

    # Run full TradingOrchestrator on the recorded JSONL -> RISK_OFF must block all BUY entries and log blocked_signals!
    db_path = tmp_path / "replay_mf.db"
    settings = AppSettings(
        _env_file=None,
        bot_mode=BotMode.REPLAY,
        llm_provider=LLMProviderType.MOCK,
        sqlite_db_path=db_path,
        dashboard_enabled=False,
    )
    orch = TradingOrchestrator(
        settings=settings,
        strategy=StrategyConfig(),
        llm_provider=MockLLMClient(),
        enable_dashboard=False,
        replay_file_path=jsonl_path,
        replay_speed=0.0,
        export_dir=tmp_path / "exports",
    )
    report = await orch.run()
    assert report.summary.trade_count == 0
    assert report.summary.decision_count == 0
    assert "market_regime_risk_off" in report.block_counts_by_symbol.get("005930", {})

    # Inspect persisted blocked_signals in SQLite
    async with Database(db_path) as db:
        repo = TradeRepository(db)
        blocked = await repo.get_blocked_signals(limit=50)
        assert any(row["block_key"] == "market_regime_risk_off" for row in blocked)
        sample = next(row for row in blocked if row["block_key"] == "market_regime_risk_off")
        parsed_ctx = json.loads(sample["context_json"])
        assert parsed_ctx["market_regime"]["regime"] == "RISK_OFF"
        assert parsed_ctx["program_supply"]["program_net_buy_krw"] == 500_000_000


# ---------------------------------------------------------------------------
# 6. SQLite Backward-Compatible Schema Migration (ALTER TABLE + blocked_signals)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sqlite_migrates_legacy_db_adding_context_json_and_blocked_signals(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy_v5.db"
    # Create a pre-PR#6 SQLite database WITHOUT `context_json` column or `blocked_signals` table
    raw_conn = sqlite3.connect(str(db_path))
    raw_conn.execute(
        """
        CREATE TABLE llm_decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            mode TEXT NOT NULL,
            symbol TEXT NOT NULL,
            detection_source TEXT NOT NULL DEFAULT '',
            detected_elapsed_sec REAL NOT NULL DEFAULT 0.0,
            trigger_type TEXT NOT NULL DEFAULT '',
            input_snapshot_json TEXT NOT NULL,
            decision_json TEXT NOT NULL,
            action TEXT NOT NULL,
            confidence REAL NOT NULL,
            reason TEXT NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            latency_ms REAL NOT NULL,
            prompt_tokens INTEGER,
            completion_tokens INTEGER,
            is_fallback INTEGER NOT NULL DEFAULT 0,
            risk_approved INTEGER NOT NULL DEFAULT 0,
            risk_reject_reason TEXT
        )
        """
    )
    raw_conn.execute(
        """
        INSERT INTO llm_decisions (
            created_at, mode, symbol, detection_source, detected_elapsed_sec,
            trigger_type, input_snapshot_json, decision_json, action, confidence,
            reason, provider, model, latency_ms, is_fallback, risk_approved
        ) VALUES (
            '2026-03-01T00:10:00+00:00', 'paper', '005930', 'condition:TAPE_EARLY_BREAK', 10.0,
            'ENTRY_FAST_TRACK', '{}', '{}', 'HOLD', 0.5, 'legacy row', 'mock', 'mock', 5.0, 0, 0
        )
        """
    )
    raw_conn.commit()
    raw_conn.close()

    # Connect via Database -> must seamlessly run ALTER TABLE and preserve legacy row
    async with Database(db_path) as db:
        repo = TradeRepository(db)
        snap = _make_breakout_snapshot()
        mf_ctx = serialize_multifactor_context(snap)
        llm_res = LLMResult(
            decision=LLMDecision(
                action=ActionType.BUY,
                confidence=0.82,
                order_type=OrderType.MARKET,
                limit_price=0,
                allocation_pct=0.20,
                take_profit_pct=1.5,
                stop_loss_pct=0.8,
                reason="멀티팩터 돌파",
            ),
            provider="mock",
            model="mock",
            latency_ms=12.5,
            usage=LLMTokenUsage(prompt_tokens=100, completion_tokens=30, total_tokens=130),
        )
        new_id = await repo.insert_decision(
            mode="paper",
            symbol="005930",
            detection_source="condition:TAPE_EARLY_BREAK",
            detected_elapsed_sec=12.0,
            trigger_type="ENTRY_FAST_TRACK",
            input_snapshot={"sym": "005930"},
            llm_result=llm_res,
            risk_approved=True,
            context_payload=mf_ctx,
        )
        assert new_id == 2

        recent = await repo.get_recent_decisions(limit=10)
        assert len(recent) == 2
        assert recent[0]["id"] == 2
        assert json.loads(recent[0]["context_json"])["candles"]["trend_3m_label"] == "NEUTRAL"
        assert recent[1]["reason"] == "legacy row"
        assert recent[1]["context_json"] is None

        blocked_id = await repo.insert_blocked_signal(
            mode="paper",
            symbol="000660",
            detection_source="condition:TAPE_EARLY_BREAK",
            block_key="program_net_sell_surge",
            block_reason="program_net_sell_surge(delta_5m=-15.0억<=-10.0억)",
            last_price=210_000,
            vwap_gap_pct=0.85,
            buy_ratio_10s=0.72,
            exec_strength_10s=155.0,
            context_payload=mf_ctx,
        )
        assert blocked_id == 1
        rows = await repo.get_blocked_signals(limit=10)
        assert len(rows) == 1
        assert rows[0]["symbol"] == "000660"
        assert rows[0]["block_key"] == "program_net_sell_surge"


def test_market_data_engine_wires_candles_regime_and_supply_zero_latency() -> None:
    now = datetime(2026, 3, 2, 0, 15, 0, tzinfo=UTC)
    regime_tracker = MarketRegimeTracker(MarketRegimeConfig())
    regime_tracker.ingest_snapshot(
        MarketRegimeSnapshot(
            regime=MarketRegimeState.RISK_ON,
            source="ka20001:201",
            index_value=355.0,
            regime_5m_change_pct=0.30,
            updated_at=now,
        )
    )
    supply_cache = ProgramSupplyCache(ProgramSupplyConfig())
    supply_cache.ingest_snapshot(
        ProgramSupplySnapshot(
            symbol="005930",
            status=SupplyStatus.AVAILABLE,
            source="ka90008",
            program_net_buy_krw=1_000_000_000,
            program_delta_5m_krw=300_000_000,
            updated_at=now,
        )
    )
    engine = MarketDataEngine(
        MarketDataConfig(),
        regime_provider=regime_tracker.get_current,
        supply_provider=supply_cache.get,
    )
    snap = engine.on_trade(
        TradeTick(
            symbol="005930",
            price=71_200,
            volume=100,
            direction=TradeDirection.BUY,
            timestamp=now,
        )
    )
    assert snap.market_regime is not None
    assert snap.market_regime.regime == MarketRegimeState.RISK_ON
    assert snap.program_supply is not None
    assert snap.program_supply.program_net_buy_krw == 1_000_000_000
    assert snap.candles.trend_3m_label == "NEUTRAL"


# ---------------------------------------------------------------------------
# 7. Real Paper-Probe Regressions: Double-Sign Parsing, ka90008 200-row 5m Delta,
#    Blank ka10010 Handling, and .jsonl.gz Compression + Retention + Loader
# ---------------------------------------------------------------------------


def test_kiwoom_double_sign_normalization_and_signed_million_krw() -> None:
    """Verify Kiwoom '--16', '--84', '++32136' strings normalize cleanly without ValueError or sign flip."""
    from tape_pilot.kiwoom.schemas import (
        normalize_kiwoom_numeric_str,
        parse_padded_float,
        parse_padded_int,
        parse_signed_million_krw,
        parse_signed_volume_with_side,
    )

    # Double minus stays single negative (never flips to positive!)
    assert normalize_kiwoom_numeric_str("--16") == "-16"
    assert normalize_kiwoom_numeric_str("--84") == "-84"
    assert normalize_kiwoom_numeric_str("---120") == "-120"
    assert normalize_kiwoom_numeric_str("++32136") == "+32136"
    assert normalize_kiwoom_numeric_str("+-16") == "-16"
    assert normalize_kiwoom_numeric_str("--") == ""

    assert parse_padded_int("--16") == -16
    assert parse_padded_int("--84") == -84
    assert parse_padded_int("++32136") == 32_136
    assert parse_padded_int("--16", absolute=True) == 16
    assert parse_padded_int("--", default=-999) == -999

    assert parse_padded_float("--0.45") == pytest.approx(-0.45)
    assert parse_padded_float("++1.25") == pytest.approx(1.25)
    assert parse_padded_float("--16.5", absolute=True) == pytest.approx(16.5)

    # Real 005930 paper probe million-KRW conversion (x 1,000,000)
    assert parse_signed_million_krw("+32136") == 32_136_000_000
    assert parse_signed_million_krw("32136") == 32_136_000_000
    assert parse_signed_million_krw("--16") == -16_000_000
    assert parse_signed_million_krw("--1200") == -1_200_000_000

    side_sell, qty_sell = parse_signed_volume_with_side("--84")
    assert side_sell == TradeDirection.SELL and qty_sell == 84
    side_buy, qty_buy = parse_signed_volume_with_side("++50")
    assert side_buy == TradeDirection.BUY and qty_buy == 50


@pytest.mark.asyncio
async def test_ka90008_200_rows_first_poll_5m_delta_million_krw_and_default_skips_ka10010() -> None:
    """Verify ka90008 200-row desc `tm` computes instant 5m delta on poll #1 in KRW and skips ka10010 by default."""
    # Build 200 realistic descending rows spaced 3s apart (total span = 597s ~ 10 minutes)
    # Latest tm = 10:59:00 (+32136M = 32,136,000,000 KRW), 5m earlier = 10:54:00 (idx 100, +30000M -> delta = +2,136,000,000 KRW)
    base_sec = 10 * 3600 + 59 * 60
    rows_200: list[dict[str, str]] = []
    for idx in range(200):
        t_sec = base_sec - idx * 3
        hh, rem = divmod(t_sec, 3600)
        mm, ss = divmod(rem, 60)
        if idx == 0:
            net_m = "+32136"
            irds = "--16"
            qty_irds = "--84"
        elif idx == 100:  # exact 300s earlier (10:54:00)
            net_m = "+30000"
            irds = "+10"
            qty_irds = "+50"
        elif idx < 100:
            net_m = f"+{32136 - idx * 20}"
            irds = "--16"
            qty_irds = "--84"
        else:
            net_m = f"+{30000 - (idx - 100) * 15}"
            irds = "+5"
            qty_irds = "+20"
        rows_200.append(
            {
                "tm": f"{hh:02d}{mm:02d}{ss:02d}",
                "prm_netprps_amt": net_m,
                "prm_netprps_amt_irds": irds,
                "prm_netprps_qty_irds": qty_irds,
            }
        )

    class _RealProbeRest:
        def __init__(self) -> None:
            self.ka10010_calls = 0

        async def get_symbol_program_trend(
            self, *, symbol: str, date: str, amt_qty_tp: str = "1"
        ) -> dict[str, Any]:
            assert symbol == "005930" and amt_qty_tp == "1"
            return {"stk_tm_prm_trde_trnsn": rows_200}

        async def get_sector_program_flow(self, *, symbol: str) -> dict[str, Any]:
            self.ka10010_calls += 1
            return {"dfrt_trst_netprps_amt": "", "ndiffpro_trst_netprps_amt": ""}

        async def get_program_trading_status(
            self, *, date: str, mrkt_tp: str, stex_tp: str = "1"
        ) -> dict[str, Any]:
            if mrkt_tp == "P00101":
                return {"stk_prm_trde_prst": [{"stk_cd": "005930", "netprps_prica": "32136"}]}
            return {"stk_prm_trde_prst": []}

    rest = _RealProbeRest()
    cache = ProgramSupplyCache(ProgramSupplyConfig(), rest_client=rest)
    now = datetime(2026, 12, 24, 1, 59, 0, tzinfo=UTC)  # 10:59:00 KST

    res = await cache.poll_symbols(["005930"], now=now)
    snap = res["005930"]
    assert snap.status == SupplyStatus.AVAILABLE
    assert snap.source == "ka90008"
    assert snap.program_net_buy_krw == 32_136_000_000
    assert snap.program_delta_5m_krw == 2_136_000_000
    assert snap.non_arb_net_buy_krw is None
    # ka10010 is disabled by default so zero wasted REST calls
    assert rest.ka10010_calls == 0

    # Also verify ka90004 `netprps_prica="32136"` converts to exact million KRW
    class _Ka90004OnlyRest(_RealProbeRest):
        async def get_symbol_program_trend(self, **_: Any) -> dict[str, Any]:
            return {"stk_tm_prm_trde_trnsn": []}

    cache_fb = ProgramSupplyCache(ProgramSupplyConfig(), rest_client=_Ka90004OnlyRest())
    res_fb = await cache_fb.poll_symbols(["005930"], now=now)
    assert res_fb["005930"].source == "ka90004:P00101"
    assert res_fb["005930"].program_net_buy_krw == 32_136_000_000


@pytest.mark.asyncio
async def test_ka10010_blank_fields_keeps_ka90008_healthy_and_latches_unavailable() -> None:
    """When opt-in ka10010 returns all empty strings on mock server, ka90008 stays AVAILABLE and stops retrying ka10010."""

    class _BlankKa10010Rest:
        def __init__(self) -> None:
            self.ka10010_calls = 0

        async def get_symbol_program_trend(self, **_: Any) -> dict[str, Any]:
            return {
                "stk_tm_prm_trde_trnsn": [
                    {"tm": "105900", "prm_netprps_amt": "--1500"},
                    {"tm": "105355", "prm_netprps_amt": "-200"},
                ]
            }

        async def get_sector_program_flow(self, *, symbol: str) -> dict[str, Any]:
            self.ka10010_calls += 1
            return {
                "dfrt_trst_netprps_amt": "",
                "ndiffpro_trst_netprps_amt": "   ",
            }

    rest = _BlankKa10010Rest()
    cache = ProgramSupplyCache(
        ProgramSupplyConfig(fetch_sector_program_detail=True),
        rest_client=rest,
    )
    now = datetime(2026, 12, 24, 1, 59, 0, tzinfo=UTC)

    res1 = await cache.poll_symbols(["005930"], now=now)
    snap1 = res1["005930"]
    assert snap1.status == SupplyStatus.AVAILABLE
    assert snap1.program_net_buy_krw == -1_500_000_000
    assert snap1.program_delta_5m_krw == -1_300_000_000
    assert snap1.non_arb_net_buy_krw is None
    assert rest.ka10010_calls == 1

    # Second poll skips ka10010 cleanly because blank response was latched
    res2 = await cache.poll_symbols(["005930"], now=now + timedelta(seconds=30))
    assert res2["005930"].status == SupplyStatus.AVAILABLE
    assert rest.ka10010_calls == 1


@pytest.mark.asyncio
async def test_tick_recorder_auto_compresses_jsonl_gz_rolls_over_and_enforces_retention(
    tmp_path: Path,
) -> None:
    """Verify .jsonl -> .jsonl.gz auto-compression, transparent gzip replay loading, daily rollover, and 30d retention."""
    import gzip
    import os

    from tape_pilot.market_data.recorder import cleanup_expired_recordings
    from tape_pilot.screener.replay_condition import ReplayConditionSimulator

    replays_dir = tmp_path / "replays"
    replays_dir.mkdir(parents=True, exist_ok=True)

    # Seed expired recordings (> 30 days old by mtime and by tape_YYYYMMDD name) + protected sample fixture
    ref_now = datetime(2026, 12, 24, 1, 0, 0, tzinfo=UTC)  # 2026-12-24 10:00 KST
    old_by_mtime = replays_dir / "old_session.jsonl.gz"
    with gzip.open(old_by_mtime, "wt", encoding="utf-8") as fp:
        fp.write('{"type":"0B"}\n')
    old_epoch = (ref_now - timedelta(days=45)).timestamp()
    os.utime(old_by_mtime, (old_epoch, old_epoch))

    old_by_name = replays_dir / "tape_20261001_090000.jsonl.gz"
    with gzip.open(old_by_name, "wt", encoding="utf-8") as fp:
        fp.write('{"type":"0B"}\n')

    recent_file = replays_dir / "tape_20261220_090000.jsonl.gz"
    with gzip.open(recent_file, "wt", encoding="utf-8") as fp:
        fp.write('{"type":"0B"}\n')

    protected_sample = replays_dir / "sample_all_scenarios.jsonl"
    protected_sample.write_text('{"type":"02"}\n', encoding="utf-8")
    os.utime(protected_sample, (old_epoch, old_epoch))

    # 1. Default TickRecorder auto-compresses on close (source .jsonl removed) and cleans expired files
    session_path = replays_dir / "session_test.jsonl"
    rec = TickRecorder(output_path=session_path, retention_days=30)
    rec.record_regime(
        MarketRegimeSnapshot(
            regime=MarketRegimeState.RISK_ON,
            source="ka20001:201",
            index_value=355.0,
            regime_5m_change_pct=0.25,
            updated_at=ref_now,
        )
    )
    rec.record_trade(
        TradeTick(
            symbol="005930",
            price=183_300,
            volume=10,
            direction=TradeDirection.BUY,
            timestamp=ref_now + timedelta(seconds=1),
        )
    )
    gz_path = rec.close(now=ref_now)
    assert gz_path is not None
    assert gz_path.name == "session_test.jsonl.gz"
    assert gz_path.exists()
    assert not session_path.exists()

    # Expired recordings deleted; recent and sample_* preserved
    assert not old_by_mtime.exists()
    assert not old_by_name.exists()
    assert recent_file.exists()
    assert protected_sample.exists()

    # 2. ReplayFeed transparently loads BOTH explicit .jsonl.gz and original .jsonl fallback path
    feed_gz = ReplayFeed.from_jsonl(gz_path)
    assert len(feed_gz.items) == 2
    assert feed_gz.items[0].kind == REPLAY_EVENT_REGIME
    assert feed_gz.items[1].kind == "0B"

    feed_fallback = ReplayFeed.from_jsonl(session_path)
    assert len(feed_fallback.items) == 2

    # ReplayConditionSimulator also transparently loads .jsonl.gz
    cond_gz = replays_dir / "cond_events.jsonl.gz"
    with gzip.open(cond_gz, "wt", encoding="utf-8") as fp:
        fp.write(
            json.dumps(
                {
                    "symbol": "A005930",
                    "condition_name": "TAPE_EARLY_BREAK",
                    "action": "I",
                    "timestamp": ref_now.isoformat(),
                }
            )
            + "\n"
        )
    sim = ReplayConditionSimulator.from_jsonl(cond_gz)
    assert len(sim.events) == 1
    assert sim.events[0].symbol == "005930"

    # 3. Daily rollover compresses Day 1 .jsonl -> .jsonl.gz automatically when KST date advances
    day1_ts = datetime(2026, 12, 24, 6, 0, 0, tzinfo=UTC)  # 2026-12-24 15:00 KST
    day2_ts = datetime(2026, 12, 25, 0, 5, 0, tzinfo=UTC)  # 2026-12-25 09:05 KST
    auto_rec = TickRecorder(replay_dir=replays_dir, retention_days=30, now=day1_ts)
    day1_jsonl = auto_rec.output_path
    auto_rec.record_trade(
        TradeTick(symbol="005930", price=183_300, volume=5, direction=TradeDirection.BUY, timestamp=day1_ts)
    )
    # Writing Day 2 tick triggers automatic daily rollover + compression of Day 1 file
    auto_rec.record_trade(
        TradeTick(symbol="005930", price=184_000, volume=5, direction=TradeDirection.BUY, timestamp=day2_ts)
    )
    day1_gz = Path(f"{day1_jsonl}.gz")
    assert day1_gz.exists()
    assert not day1_jsonl.exists()
    assert auto_rec.output_path != day1_jsonl

    day2_gz = auto_rec.close(now=day2_ts)
    assert day2_gz is not None and day2_gz.suffix == ".gz" and day2_gz.exists()
    assert len(ReplayFeed.from_jsonl(day1_gz).items) == 1
    assert len(ReplayFeed.from_jsonl(day2_gz).items) == 1

    # Direct cleanup helper returns empty list when nothing else is expired
    assert cleanup_expired_recordings(replays_dir, retention_days=30, now=day2_ts) == []


@pytest.mark.asyncio
async def test_program_supply_ka90008_sequential_pacing_and_429_resilience() -> None:
    """Verify ka90008 polls symbols sequentially with >= 0.40s pacing (no burst) and halts cycle on HTTP 429."""
    import asyncio

    from tape_pilot.kiwoom.exceptions import KiwoomRateLimitError

    events: list[str] = []
    sleeps: list[float] = []
    active_calls = 0
    max_concurrent_calls = 0

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)
        events.append(f"sleep:{delay:.2f}")

    class _PacingRest:
        def __init__(self, rate_limit_symbol: str | None = None) -> None:
            self.rate_limit_symbol = rate_limit_symbol
            self.called_symbols: list[str] = []

        async def get_symbol_program_trend(
            self, *, symbol: str, date: str, amt_qty_tp: str = "1"
        ) -> dict[str, Any]:
            nonlocal active_calls, max_concurrent_calls
            active_calls += 1
            max_concurrent_calls = max(max_concurrent_calls, active_calls)
            try:
                events.append(f"call:{symbol}")
                self.called_symbols.append(symbol)
                await asyncio.sleep(0)
                if symbol == self.rate_limit_symbol:
                    raise KiwoomRateLimitError("Kiwoom REST 429 rate limit exhausted on TR ka90008")
                return {
                    "stk_tm_prm_trde_trnsn": [
                        {"tm": "105900", "prm_netprps_amt": "+1000"},
                        {"tm": "105400", "prm_netprps_amt": "+900"},
                    ]
                }
            finally:
                active_calls -= 1

    # 1. Default 0.40s pacing across 4 symbols (with duplicate input deduplicated)
    rest = _PacingRest()
    cache = ProgramSupplyCache(ProgramSupplyConfig(), rest_client=rest, sleep=fake_sleep)
    now = datetime(2026, 12, 24, 1, 59, 0, tzinfo=UTC)

    res = await cache.poll_symbols(["005930", "000660", "A005930", "035420", "005380"], now=now)
    assert set(res.keys()) == {"005930", "000660", "035420", "005380"}
    assert max_concurrent_calls == 1
    assert sleeps == [pytest.approx(0.40), pytest.approx(0.40), pytest.approx(0.40)]
    assert events == [
        "call:005930",
        "sleep:0.40",
        "call:000660",
        "sleep:0.40",
        "call:035420",
        "sleep:0.40",
        "call:005380",
    ]

    # 2. Configurable custom pacing interval (e.g. 0.75s)
    custom_sleeps: list[float] = []

    async def custom_sleep(delay: float) -> None:
        custom_sleeps.append(delay)

    cache_custom = ProgramSupplyCache(
        ProgramSupplyConfig(symbol_poll_pacing_seconds=0.75),
        rest_client=_PacingRest(),
        sleep=custom_sleep,
    )
    await cache_custom.poll_symbols(["005930", "000660"], now=now)
    assert custom_sleeps == [pytest.approx(0.75)]

    # 3. Transient HTTP 429 halts remaining symbols in current cycle WITHOUT permanently disabling ka90008
    rest_429 = _PacingRest(rate_limit_symbol="000660")
    cache_429 = ProgramSupplyCache(ProgramSupplyConfig(), rest_client=rest_429, sleep=custom_sleep)
    res_429 = await cache_429.poll_symbols(["005930", "000660", "035420"], now=now)
    assert list(res_429.keys()) == ["005930"]
    assert rest_429.called_symbols == ["005930", "000660"]  # Did NOT hammer 035420 after 429!

    # Next cycle after transient 429 recovers cleanly using ka90008 (not permanently disabled)
    rest_429.rate_limit_symbol = None
    res_recovered = await cache_429.poll_symbols(
        ["005930", "000660"],
        now=now + timedelta(seconds=30),
    )
    assert res_recovered["000660"].status == SupplyStatus.AVAILABLE
    assert res_recovered["000660"].source == "ka90008"


