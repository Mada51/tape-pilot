"""Regression tests for 2026-12-28 P0 (KST daily counter/rollover) and P1 (active condition fallback)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from datetime import UTC, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from tape_pilot.config import (
    AppSettings,
    BotMode,
    ConditionRuleConfig,
    LLMProviderType,
    PersonalityPreset,
    ScreenerConfig,
    ScreenerMode,
    StrategyConfig,
    load_strategy_config,
)
from tape_pilot.execution.kiwoom_broker import KiwoomBroker
from tape_pilot.kiwoom.exceptions import KiwoomWebSocketError
from tape_pilot.llm_agent.client import LLMResult, LLMTokenUsage, MockLLMClient
from tape_pilot.llm_agent.triggers import TriggerEngine
from tape_pilot.main import TradingOrchestrator
from tape_pilot.models import (
    ActionType,
    CloseReason,
    ConditionEvent,
    FeatureSnapshot,
    FillEvent,
    LLMDecision,
    OrderbookFeatures,
    OrderRecord,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    PositionState,
    PriceContextFeatures,
    TradeFlowFeatures,
)
from tape_pilot.screener.condition import ConditionSearchScreener
from tape_pilot.screener.ranking import RankingRestScreener
from tape_pilot.screener.watchlist import WatchlistManager
from tape_pilot.storage import Database, TradeRepository

REPO_ROOT = Path(__file__).resolve().parents[2]
_KST = timezone(timedelta(hours=9))


def _make_entry_snapshot(
    *,
    symbol: str = "005930",
    ts: datetime,
    last_price: int = 71_300,
) -> FeatureSnapshot:
    return FeatureSnapshot(
        symbol=symbol,
        timestamp=ts,
        orderbook=OrderbookFeatures(
            best_bid=last_price - 100,
            best_ask=last_price,
            bid_total_3=10_000,
            ask_total_3=12_000,
            bid_total_5=15_000,
            ask_total_5=18_000,
            bid_ask_ratio_5=0.85,
            spread_ticks=1,
        ),
        trade_flow=TradeFlowFeatures(
            tick_count_10s=25,
            tick_count_1m=80,
            buy_vol_10s=7_200,
            sell_vol_10s=2_800,
            buy_vol_ratio_10s=0.72,
            buy_vol_ratio_1m=0.60,
            exec_strength_10s=160.0,
            exec_strength_1m=130.0,
            exec_strength_diff_10s=20.0,
            ticks_per_sec_10s=2.5,
            ticks_per_sec_1m=1.3,
            tick_acceleration=1.8,
            window_span_sec=65.0,
        ),
        price_context=PriceContextFeatures(
            last_price=last_price,
            vwap=70_450.0,
            vwap_deviation_pct=1.2,
            high_1m=last_price,
            low_1m=70_800,
            day_high=last_price,
            from_high_1m_pct=0.0,
            from_day_high_pct=0.0,
            breakout_1m_high=True,
        ),
        detection_source="condition:TAPE_EARLY_BREAK",
        detected_elapsed_sec=20.0,
    )


def _make_buy_decision() -> LLMDecision:
    return LLMDecision(
        action=ActionType.BUY,
        confidence=0.85,
        order_type=OrderType.MARKET,
        limit_price=0,
        allocation_pct=0.20,
        take_profit_pct=1.5,
        stop_loss_pct=0.8,
        reason="매도벽 돌파 수급 유입",
    )


async def _insert_closed_position(
    repo: TradeRepository,
    *,
    symbol: str,
    opened_at: datetime,
    closed_at: datetime,
    realized_pnl_krw: float,
    order_seq: int,
) -> int:
    pos = Position(
        symbol=symbol,
        quantity=10,
        entry_avg_price=70_000.0,
        take_profit_pct=1.5,
        stop_loss_pct=0.8,
        high_water_mark=70_500.0,
        detection_source="condition:TAPE_EARLY_BREAK",
        exit_price=70_000.0 + (realized_pnl_krw / 10.0),
        exit_reason=CloseReason.HARD_SL if realized_pnl_krw < 0 else CloseReason.HARD_TP,
        realized_pnl_krw=realized_pnl_krw,
        realized_pnl_pct=round((realized_pnl_krw / 700_000.0) * 100.0, 2),
        state=PositionState.CLOSED,
        opened_at=opened_at,
        closed_at=closed_at,
    )
    pos_id = await repo.close_position(pos)
    ord_id = f"ord_hist_{order_seq}"
    await repo.record_fill_and_update_order(
        OrderRecord(
            order_id=ord_id,
            kiwoom_ord_no=f"K-{order_seq}",
            symbol=symbol,
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            req_price=0,
            req_qty=10,
            filled_qty=10,
            avg_fill_price=70_000.0,
            expected_price=70_000,
            status=OrderStatus.FILLED,
            created_at=closed_at,
            updated_at=closed_at,
        ),
        FillEvent(
            kiwoom_ord_no=f"K-{order_seq}",
            order_id=ord_id,
            symbol=symbol,
            side=OrderSide.SELL,
            exec_price=70_000,
            exec_qty=10,
            expected_price=70_000,
            slippage_bps=5.0,
            timestamp=closed_at,
        ),
    )
    await repo.insert_decision(
        mode="paper",
        symbol=symbol,
        detection_source="condition:TAPE_EARLY_BREAK",
        detected_elapsed_sec=10.0,
        trigger_type="ENTRY_FAST_TRACK",
        input_snapshot={"sym": symbol},
        llm_result=LLMResult(
            decision=_make_buy_decision(),
            provider="mock",
            model="mock",
            latency_ms=100.0,
            usage=LLMTokenUsage(),
        ),
        risk_approved=True,
        created_at=opened_at,
    )
    return pos_id


@pytest.mark.asyncio
async def test_paper_startup_ignores_prior_day_trades_and_handles_kst_utc_boundary(
    tmp_path: Path,
) -> None:
    """(a) 23 trades on 12/24 + 12/27 23:59:59 KST leave 12/28 daily_entry_count==0 and PnL==0."""
    db_path = tmp_path / "paper_prior.db"
    async with Database(db_path) as db:
        repo = TradeRepository(db)
        base_1224 = datetime(2026, 12, 24, 9, 10, 0, tzinfo=_KST).astimezone(UTC)
        for i in range(23):
            opened = base_1224 + timedelta(minutes=i)
            await _insert_closed_position(
                repo,
                symbol="005930",
                opened_at=opened,
                closed_at=opened + timedelta(seconds=30),
                realized_pnl_krw=-30_000.0,  # -690,000 KRW total (> -5% breaker on 10M)
                order_seq=i + 1,
            )

        # UTC 2026-12-27T14:59:59+00:00 == KST 2026-12-27 23:59:59 (prior KST day)
        just_before_kst_midnight = datetime(2026, 12, 27, 14, 59, 59, tzinfo=UTC)
        await _insert_closed_position(
            repo,
            symbol="000660",
            opened_at=just_before_kst_midnight - timedelta(seconds=20),
            closed_at=just_before_kst_midnight,
            realized_pnl_krw=-50_000.0,
            order_seq=100,
        )

    boot_utc = datetime(2026, 12, 28, 0, 5, 0, tzinfo=UTC)  # 2026-12-28 09:05:00 KST
    settings = AppSettings(
        _env_file=None,
        bot_mode=BotMode.PAPER,
        sqlite_db_path=db_path,
        kiwoom_app_key="dummy-app-key",
        kiwoom_app_secret="dummy-app-secret",
        llm_provider=LLMProviderType.MOCK,
        dashboard_enabled=False,
    )
    strategy = load_strategy_config(REPO_ROOT / "config" / "strategy.yaml")
    orch = TradingOrchestrator(
        settings=settings,
        strategy=strategy,
        llm_provider=MockLLMClient(),
        enable_dashboard=False,
        export_dir=tmp_path / "exports",
        clock=lambda: boot_utc,
    )
    await orch.setup(connect_external=False)
    try:
        assert orch.trigger_engine.daily_entry_count == 0
        assert orch.trigger_engine.get_trade_reentry_count("005930") == 0
        assert isinstance(orch.broker, KiwoomBroker)
        assert orch.broker.daily_realized_pnl_krw == 0.0

        # TriggerEngine & RiskManager must NOT block with max_daily_trades_reached or circuit breaker
        snap = _make_entry_snapshot(symbol="035420", ts=boot_utc + timedelta(seconds=10))
        orch.trigger_engine.register_symbol("035420", subscribed_at=boot_utc)
        trig = orch.trigger_engine.evaluate(snap, now=boot_utc + timedelta(seconds=10))
        assert trig.triggered is True, f"Unexpected trigger block: {trig.block_reason}"

        risk_res = orch.risk_manager.evaluate_decision(
            decision=_make_buy_decision(),
            snapshot=snap,
            available_cash_krw=10_000_000,
            total_equity_krw=10_000_000,
            daily_realized_pnl_krw=orch.broker.daily_realized_pnl_krw,
            daily_trade_count=orch.trigger_engine.daily_entry_count,
            open_positions={},
            now=boot_utc + timedelta(seconds=10),
        )
        assert risk_res.approved is True, f"Unexpected risk reject: {risk_res.reject_reason}"

        # Dashboard /api/state MUST scope summary & realized PnL to KST today only
        await orch._refresh_dashboard_state(emit=False)
        transport = httpx.ASGITransport(app=orch.dashboard_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            state = (await client.get("/api/state")).json()
        assert state["summary"]["trade_count"] == 0
        assert state["status"]["daily_realized_pnl_krw"] == 0.0

        # UTC 2026-12-27T15:00:00+00:00 == KST 2026-12-28 00:00:00 MUST belong to 2026-12-28
        exact_kst_midnight = datetime(2026, 12, 27, 15, 0, 0, tzinfo=UTC)
        await _insert_closed_position(
            repo=orch.repository,
            symbol="035720",
            opened_at=exact_kst_midnight,
            closed_at=exact_kst_midnight + timedelta(seconds=15),
            realized_pnl_krw=25_000.0,
            order_seq=101,
        )
        s_1227 = await orch.repository.get_daily_summary(trade_date="2026-12-27")
        s_1228 = await orch.repository.get_daily_summary(trade_date="2026-12-28")
        assert s_1227.trade_count == 1
        assert s_1227.total_realized_pnl_krw == pytest.approx(-50_000.0)
        assert s_1228.trade_count == 1
        assert s_1228.decision_count == 1
        assert s_1228.total_realized_pnl_krw == pytest.approx(25_000.0)
        assert await orch.repository.count_daily_entries(trade_date="2026-12-28") == 1
        exits_1228 = await orch.repository.get_daily_symbol_exit_stats(trade_date="2026-12-28")
        assert set(exits_1228.keys()) == {"035720"}
        assert exits_1228["035720"][0] == 1
    finally:
        await orch.shutdown(export_csv=False)


@pytest.mark.asyncio
async def test_kst_midnight_rollover_resets_counters_reentries_pnl_and_circuit_breaker(
    tmp_path: Path,
) -> None:
    """(b) Advancing across KST midnight resets entry count, reentry history, PnL, CB, and EOD flag."""
    clock_box = [datetime(2026, 12, 28, 14, 59, 55, tzinfo=UTC)]  # 2026-12-28 23:59:55 KST
    settings = AppSettings(
        _env_file=None,
        bot_mode=BotMode.PAPER,
        sqlite_db_path=tmp_path / "paper_rollover.db",
        kiwoom_app_key="dummy-app-key",
        kiwoom_app_secret="dummy-app-secret",
        llm_provider=LLMProviderType.MOCK,
        dashboard_enabled=False,
    )
    strategy = load_strategy_config(REPO_ROOT / "config" / "strategy.yaml")
    orch = TradingOrchestrator(
        settings=settings,
        strategy=strategy,
        llm_provider=MockLLMClient(),
        enable_dashboard=False,
        export_dir=tmp_path / "exports",
        clock=lambda: clock_box[0],
    )
    await orch.setup(connect_external=False)
    try:
        # Exhaust 12/28 limits: 12 entries, 005930 reentered 3 times, -600k loss, EOD flag set
        orch.trigger_engine.set_daily_entry_count(12, trade_date=datetime(2026, 12, 28).date(), force=True)
        for _ in range(3):
            orch.trigger_engine.record_position_closed("005930", closed_at=clock_box[0])
        assert isinstance(orch.broker, KiwoomBroker)
        orch.broker.set_daily_realized_pnl(-600_000.0)
        tripped, _ = orch.risk_manager.is_circuit_breaker_tripped(
            daily_realized_pnl_krw=-600_000.0,
            total_equity_krw=10_000_000,
        )
        assert tripped is True
        assert orch.risk_manager.circuit_breaker_tripped is True
        orch._eod_close_done = True

        # Cross KST midnight -> 2026-12-29 00:00:05 KST
        clock_box[0] = datetime(2026, 12, 28, 15, 0, 5, tzinfo=UTC)
        await orch.run_housekeeping_tick()

        assert orch.trigger_engine.daily_entry_count == 0
        assert orch.trigger_engine.get_trade_reentry_count("005930") == 0
        assert orch.broker.daily_realized_pnl_krw == 0.0
        assert orch.risk_manager.circuit_breaker_tripped is False
        assert orch._eod_close_done is False

        # Morning entry on 12/29 09:05 KST passes both TriggerEngine & RiskManager
        t_morning = datetime(2026, 12, 29, 0, 5, 0, tzinfo=UTC)
        orch.trigger_engine.register_symbol("005930", subscribed_at=t_morning)
        snap = _make_entry_snapshot(symbol="005930", ts=t_morning + timedelta(seconds=10))
        trig = orch.trigger_engine.evaluate(snap, now=t_morning + timedelta(seconds=10))
        assert trig.triggered is True, f"Unexpected trigger block: {trig.block_reason}"
        risk_res = orch.risk_manager.evaluate_decision(
            decision=_make_buy_decision(),
            snapshot=snap,
            available_cash_krw=10_000_000,
            total_equity_krw=10_000_000,
            daily_realized_pnl_krw=orch.broker.daily_realized_pnl_krw,
            daily_trade_count=orch.trigger_engine.daily_entry_count,
            open_positions={},
            now=t_morning + timedelta(seconds=10),
        )
        assert risk_res.approved is True
    finally:
        await orch.shutdown(export_csv=False)

    # Standalone TriggerEngine.evaluate() also resets at KST midnight boundary
    engine = TriggerEngine(StrategyConfig(preset=PersonalityPreset.AGGRESSIVE))
    t_before = datetime(2026, 12, 28, 14, 59, 55, tzinfo=UTC)
    t_after = datetime(2026, 12, 28, 15, 0, 5, tzinfo=UTC)
    engine.register_symbol("005930", subscribed_at=t_before - timedelta(seconds=10))
    engine.set_daily_entry_count(12, trade_date=t_before.astimezone(_KST).date(), force=True)
    engine.record_position_closed("005930", closed_at=t_before)
    assert engine.daily_entry_count == 12
    assert engine.get_trade_reentry_count("005930") == 1
    engine.evaluate(_make_entry_snapshot(symbol="005930", ts=t_after), now=t_after)
    assert engine.daily_entry_count == 0
    assert engine.get_trade_reentry_count("005930") == 0


class _RecordingSubscriber:
    def __init__(self) -> None:
        self.events: list[tuple[str, list[str]]] = []

    async def unsubscribe_symbols(
        self,
        symbols: Iterable[str],
        tr_types: Iterable[str] = ("0B", "0D"),
    ) -> None:
        del tr_types
        self.events.append(("REMOVE", sorted(symbols)))

    async def subscribe_symbols(
        self,
        symbols: Iterable[str],
        tr_types: Iterable[str] = ("0B", "0D"),
    ) -> None:
        del tr_types
        self.events.append(("REG", sorted(symbols)))


class _FakeConditionWS:
    def __init__(self, *, fail_register: bool = False) -> None:
        self.fail_register = fail_register
        self.handlers: list[Callable[[ConditionEvent], Awaitable[None]]] = []
        self.registered: list[str] = []

    def on_condition(self, handler: Callable[[ConditionEvent], Awaitable[None]]) -> None:
        self.handlers.append(handler)

    async def fetch_condition_list(self, *, timeout: float | None = None) -> dict[str, str]:
        del timeout
        return {"TAPE_GAP_NEW_HIGH": "1", "TAPE_EARLY_BREAK": "2"}

    async def register_condition_by_name(
        self,
        condition_name: str,
        *,
        stex_tp: str = "K",
        timeout: float | None = None,
    ) -> list[ConditionEvent]:
        del stex_tp, timeout
        if self.fail_register:
            raise KiwoomWebSocketError("condition search unavailable")
        self.registered.append(condition_name)
        return []

    async def unregister_condition_by_name(self, condition_name: str) -> None:
        if condition_name in self.registered:
            self.registered.remove(condition_name)


@pytest.mark.asyncio
async def test_active_conditions_suppress_fallback_across_refresh_and_hybrid_modes() -> None:
    """(c) Active real-time conditions prevent fallback activation even with empty/failing polls."""
    cfg = ScreenerConfig(
        mode=ScreenerMode.CONDITION,
        max_watchlist_size=5,
        conditions=[
            ConditionRuleConfig(
                name="TAPE_GAP_NEW_HIGH",
                active_from="09:02",
                active_to="09:40",
                priority=1,
            ),
            ConditionRuleConfig(
                name="TAPE_EARLY_BREAK",
                active_from="09:02",
                active_to="10:30",
                priority=2,
            ),
        ],
        fallback_watchlist=["005930", "000660", "035420", "035720", "005380"],
    )
    sub = _RecordingSubscriber()
    fake_ws = _FakeConditionWS()
    cond_screener = ConditionSearchScreener(cfg, ws_client=fake_ws)
    manager = WatchlistManager(cfg, subscriber=sub, condition_screener=cond_screener)

    # Pre-market 08:50 KST (no active conditions) -> fallback is active
    wl_pre = await manager.refresh(now_kst=time(8, 50))
    assert manager.using_fallback is True
    assert wl_pre == ["005930", "000660", "035420", "035720", "005380"]
    sub.events.clear()

    # Regular session 09:05 KST -> 2 conditions registered, 0 matches yet: MUST drop fallback!
    wl_open = await manager.refresh(now_kst=time(9, 5))
    assert cond_screener.has_active_conditions is True
    assert manager.active_condition_names == ["TAPE_EARLY_BREAK", "TAPE_GAP_NEW_HIGH"]
    assert manager.using_fallback is False
    assert wl_open == []
    assert sub.events == [("REMOVE", ["000660", "005380", "005930", "035420", "035720"])]

    # Repeated 4-minute refresh cycles with empty candidate pool MUST keep fallback suppressed
    for t_poll in (time(9, 9), time(9, 13), time(9, 17)):
        wl_poll = await manager.refresh(now_kst=t_poll)
        assert manager.using_fallback is False
        assert wl_poll == []

    # Direct reconcile([], allow_fallback=True) while conditions are active MUST still suppress fallback
    assert await manager.reconcile([], allow_fallback=True) == []
    assert manager.using_fallback is False

    # Off-hours 15:00 KST (all conditions expired) -> fallback allowed again
    wl_off = await manager.refresh(now_kst=time(15, 0))
    assert cond_screener.has_active_conditions is False
    assert manager.using_fallback is True
    assert wl_off == ["005930", "000660", "035420", "035720", "005380"]

    # Hybrid mode with active conditions + empty/failing ranking poll MUST NOT activate fallback
    class _EmptyFailingRankingREST:
        async def get_trading_value_ranking(self, **kwargs: Any) -> dict[str, Any]:
            del kwargs
            raise RuntimeError("ranking temporarily unavailable")

    hybrid_cfg = cfg.model_copy(update={"mode": ScreenerMode.HYBRID})
    hybrid_ws = _FakeConditionWS()
    hybrid_cond = ConditionSearchScreener(hybrid_cfg, ws_client=hybrid_ws)
    hybrid_rank = RankingRestScreener(hybrid_cfg, rest_client=_EmptyFailingRankingREST())
    hybrid_mgr = WatchlistManager(
        hybrid_cfg,
        subscriber=_RecordingSubscriber(),
        condition_screener=hybrid_cond,
        ranking_screener=hybrid_rank,
    )
    wl_hybrid = await hybrid_mgr.refresh(now_kst=time(9, 10))
    assert hybrid_cond.has_active_conditions is True
    assert hybrid_mgr.using_fallback is False
    assert wl_hybrid == []

    # Total condition registration failure (0 active conditions) MUST fall back safely
    broken_ws = _FakeConditionWS(fail_register=True)
    broken_cond = ConditionSearchScreener(cfg, ws_client=broken_ws)
    broken_mgr = WatchlistManager(cfg, subscriber=_RecordingSubscriber(), condition_screener=broken_cond)
    wl_broken = await broken_mgr.refresh(now_kst=time(9, 10))
    assert broken_mgr.using_fallback is True
    assert wl_broken == ["005930", "000660", "035420", "035720", "005380"]


@pytest.mark.asyncio
async def test_dashboard_condition_badge_shows_active_count_over_fallback(tmp_path: Path) -> None:
    """Dashboard /api/state and app.js display active condition count instead of FALLBACK 감시."""
    settings = AppSettings(
        _env_file=None,
        bot_mode=BotMode.PAPER,
        sqlite_db_path=tmp_path / "dash_cond.db",
        kiwoom_app_key="dummy-app-key",
        kiwoom_app_secret="dummy-app-secret",
        llm_provider=LLMProviderType.MOCK,
        dashboard_enabled=False,
    )
    strategy = load_strategy_config(REPO_ROOT / "config" / "strategy.yaml")
    orch = TradingOrchestrator(
        settings=settings,
        strategy=strategy,
        llm_provider=MockLLMClient(),
        enable_dashboard=False,
        export_dir=tmp_path / "exports",
    )
    await orch.setup(connect_external=False)
    try:
        assert orch.condition_screener is not None
        orch.condition_screener._registered_conditions = {"TAPE_GAP_NEW_HIGH", "TAPE_EARLY_BREAK"}
        orch.watchlist._using_fallback = True  # Simulate stale flag; dashboard must still suppress it
        await orch._refresh_dashboard_state(emit=False)

        transport = httpx.ASGITransport(app=orch.dashboard_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            state = (await client.get("/api/state")).json()
            js = (await client.get("/static/app.js")).text

        assert state["status"]["active_conditions"] == ["TAPE_EARLY_BREAK", "TAPE_GAP_NEW_HIGH"]
        assert state["status"]["using_fallback"] is False
        assert "조건식: ${conds.length}종 감시중" in js
        assert js.index("if (conds.length > 0)") < js.index("else if (status.using_fallback)")
    finally:
        await orch.shutdown(export_csv=False)
