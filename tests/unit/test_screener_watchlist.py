"""Unit tests for ConditionSearchScreener, RankingRestScreener, WatchlistManager, and ReplayConditionSimulator."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from typing import Any

import pytest

from tape_pilot.config import ConditionRuleConfig, ScreenerConfig, ScreenerMode
from tape_pilot.kiwoom.exceptions import KiwoomWebSocketError
from tape_pilot.models.market import ConditionAction, ConditionEvent
from tape_pilot.screener import (
    ConditionSearchScreener,
    RankingRestScreener,
    ReplayConditionSimulator,
    WatchlistCandidate,
    WatchlistManager,
    build_sample_early_break_events,
)


class _RecordingSubscriber:
    """Mock MarketSubscriber recording exact unsubscribe/subscribe call order."""

    def __init__(self) -> None:
        self.events: list[tuple[str, list[str]]] = []
        self.subscribed: set[str] = set()

    async def unsubscribe_symbols(
        self,
        symbols: Iterable[str],
        tr_types: Iterable[str] = ("0B", "0D"),
    ) -> None:
        del tr_types
        syms = sorted(symbols)
        self.events.append(("REMOVE", syms))
        self.subscribed.difference_update(syms)

    async def subscribe_symbols(
        self,
        symbols: Iterable[str],
        tr_types: Iterable[str] = ("0B", "0D"),
    ) -> None:
        del tr_types
        syms = sorted(symbols)
        self.events.append(("REG", syms))
        self.subscribed.update(syms)


class _FakeConditionWS:
    """Mock ConditionWSClient for testing ConditionSearchScreener."""

    def __init__(self, *, fail_register: bool = False) -> None:
        self.fail_register = fail_register
        self.handlers: list[Callable[[ConditionEvent], Awaitable[None]]] = []
        self.registered: list[tuple[str, str]] = []
        self.unregistered: list[str] = []

    def on_condition(self, handler: Callable[[ConditionEvent], Awaitable[None]]) -> None:
        self.handlers.append(handler)

    async def fetch_condition_list(self, *, timeout: float | None = None) -> dict[str, str]:
        del timeout
        return {"TAPE_EARLY_BREAK": "0"}

    async def register_condition_by_name(
        self,
        condition_name: str,
        *,
        stex_tp: str = "K",
        timeout: float | None = None,
    ) -> list[ConditionEvent]:
        del timeout
        if self.fail_register:
            raise KiwoomWebSocketError("Mock server condition search unavailable")
        self.registered.append((condition_name, stex_tp))
        return []

    async def unregister_condition_by_name(self, condition_name: str) -> None:
        self.unregistered.append(condition_name)

    async def emit(self, event: ConditionEvent) -> None:
        for h in self.handlers:
            await h(event)


@pytest.mark.asyncio
async def test_condition_screener_window_lifecycle_and_reentry_tracking() -> None:
    cfg = ScreenerConfig(
        mode=ScreenerMode.CONDITION,
        conditions=[
            ConditionRuleConfig(
                name="TAPE_EARLY_BREAK",
                active_from="09:02",
                active_to="10:30",
                priority=1,
            )
        ],
    )
    fake_ws = _FakeConditionWS()
    screener = ConditionSearchScreener(cfg, ws_client=fake_ws)

    # Inside window (09:10 KST) -> registers TAPE_EARLY_BREAK with stex_tp="K"
    assert await screener.sync_active_conditions(now_kst=time(9, 10)) is True
    assert fake_ws.registered == [("TAPE_EARLY_BREAK", "K")]

    t0 = datetime(2026, 12, 23, 0, 10, 0, tzinfo=UTC)
    # Initial snapshot match vs realtime I -> D -> I reentry
    await fake_ws.emit(
        ConditionEvent(
            symbol="A005930",
            condition_name="TAPE_EARLY_BREAK",
            seq="0",
            action=ConditionAction.SNAPSHOT,
            is_initial=True,
            timestamp=t0,
        )
    )
    await fake_ws.emit(
        ConditionEvent(
            symbol="A000660",
            condition_name="TAPE_EARLY_BREAK",
            seq="0",
            action=ConditionAction.INSERT,
            is_initial=False,
            timestamp=t0 + timedelta(seconds=10),
        )
    )
    await fake_ws.emit(
        ConditionEvent(
            symbol="A000660",
            condition_name="TAPE_EARLY_BREAK",
            seq="0",
            action=ConditionAction.DELETE,
            is_initial=False,
            timestamp=t0 + timedelta(seconds=30),
        )
    )
    await fake_ws.emit(
        ConditionEvent(
            symbol="A000660",
            condition_name="TAPE_EARLY_BREAK",
            seq="0",
            action=ConditionAction.INSERT,
            is_initial=False,
            timestamp=t0 + timedelta(seconds=60),
        )
    )

    meta_hynix = screener.get_symbol_metadata("000660")
    assert meta_hynix is not None
    assert meta_hynix.detection_source == "condition:TAPE_EARLY_BREAK"
    assert meta_hynix.first_detected_at == t0 + timedelta(seconds=10)
    assert meta_hynix.last_detected_at == t0 + timedelta(seconds=60)
    assert meta_hynix.reentry_count == 1
    assert screener.stats == {
        "initial_matches": 1,
        "realtime_inserts": 2,
        "realtime_deletes": 1,
        "active_symbols": 2,
    }

    # Outside window (10:35 KST) -> unregisters via CNSRCLR
    assert await screener.sync_active_conditions(now_kst=time(10, 35)) is True
    assert fake_ws.unregistered == ["TAPE_EARLY_BREAK"]
    assert screener.get_candidates() == []


@pytest.mark.asyncio
async def test_watchlist_protects_held_positions_and_removes_before_registering() -> None:
    cfg = ScreenerConfig(mode=ScreenerMode.CONDITION, max_watchlist_size=3)
    sub = _RecordingSubscriber()
    manager = WatchlistManager(cfg, subscriber=sub)

    t0 = datetime(2026, 12, 23, 0, 5, 0, tzinfo=UTC)
    initial_cands = [
        WatchlistCandidate(symbol="005930", detection_source="condition:TAPE_EARLY_BREAK", priority=1, score=100, last_detected_at=t0),
        WatchlistCandidate(symbol="000660", detection_source="condition:TAPE_EARLY_BREAK", priority=1, score=90, last_detected_at=t0),
        WatchlistCandidate(symbol="035420", detection_source="condition:TAPE_EARLY_BREAK", priority=1, score=80, last_detected_at=t0),
    ]
    wl1 = await manager.reconcile(initial_cands)
    assert set(wl1) == {"005930", "000660", "035420"}

    # Mark 035420 as an open held position, then drop it from live candidates while 2 new symbols arrive!
    manager.mark_held("A035420")
    sub.events.clear()

    next_cands = [
        WatchlistCandidate(symbol="005380", detection_source="condition:TAPE_EARLY_BREAK", priority=1, score=120, last_detected_at=t0 + timedelta(seconds=10)),
        WatchlistCandidate(symbol="035720", detection_source="condition:TAPE_EARLY_BREAK", priority=1, score=110, last_detected_at=t0 + timedelta(seconds=10)),
        WatchlistCandidate(symbol="005930", detection_source="condition:TAPE_EARLY_BREAK", priority=1, score=95, last_detected_at=t0 + timedelta(seconds=10)),
    ]
    wl2 = await manager.reconcile(next_cands)

    # 035420 MUST remain protected despite leaving condition candidates; max size = 3 -> 005380, 035720 fill remaining 2 slots
    assert "035420" in wl2
    assert len(wl2) == 3
    assert set(wl2) == {"035420", "005380", "035720"}

    # Strict ordering guarantee: REMOVE old symbols completes strictly BEFORE REG new symbols
    assert len(sub.events) == 2
    assert sub.events[0] == ("REMOVE", ["000660", "005930"])
    assert sub.events[1] == ("REG", ["005380", "035720"])


@pytest.mark.asyncio
async def test_watchlist_falls_back_safely_when_condition_or_ranking_fails() -> None:
    cfg = ScreenerConfig(
        mode=ScreenerMode.CONDITION,
        max_watchlist_size=3,
        fallback_watchlist=["A005930", "A000660", "A035420", "A035720"],
    )
    sub = _RecordingSubscriber()
    broken_ws = _FakeConditionWS(fail_register=True)
    cond_screener = ConditionSearchScreener(cfg, ws_client=broken_ws)
    manager = WatchlistManager(cfg, subscriber=sub, condition_screener=cond_screener)

    wl = await manager.refresh(now_kst=time(9, 10))
    assert manager.using_fallback is True
    assert wl == ["005930", "000660", "035420"]
    meta = manager.get_symbol_metadata("005930")
    assert meta is not None
    assert meta.detection_source == "fallback"


@pytest.mark.asyncio
async def test_ranking_screener_filters_and_hybrid_mode_merges() -> None:
    class _FakeREST:
        async def get_trading_value_ranking(self, **kwargs: Any) -> dict[str, Any]:
            del kwargs
            return {
                "return_code": 0,
                # Kiwoom ka10032 trde_prica is in million-KRW units (e.g., 50000 = 500억 KRW)
                "trde_prica_upper": [
                    {"stk_cd": "A005930", "flu_rt": "+4.5", "trde_prica": "50000", "cntr_str": "140.0"},
                    {"stk_cd": "A000660", "flu_rt": "+0.5", "trde_prica": "80000", "cntr_str": "150.0"},  # too low change_pct
                    {"stk_cd": "A035420", "flu_rt": "+20.0", "trde_prica": "50000", "cntr_str": "150.0"},  # too high change_pct
                    {"stk_cd": "A000270", "flu_rt": "+5.0", "trde_prica": "5000", "cntr_str": "135.0"},  # 50억 < 100억 min_trading_value_krw
                    {"stk_cd": "A005380", "flu_rt": "+6.2", "trde_prica": "25000", "cntr_str": "125.0"},
                ],
            }

    cfg = ScreenerConfig(mode=ScreenerMode.HYBRID, max_watchlist_size=5)
    sub = _RecordingSubscriber()
    cond_screener = ConditionSearchScreener(cfg)
    ranking_screener = RankingRestScreener(cfg, rest_client=_FakeREST())
    manager = WatchlistManager(
        cfg,
        subscriber=sub,
        condition_screener=cond_screener,
        ranking_screener=ranking_screener,
        trade_reentry_provider=lambda s: 2 if s == "005380" else 0,
    )

    # Inject one condition symbol (035720) with priority 1
    await cond_screener.handle_condition_event(
        ConditionEvent(
            symbol="A035720",
            condition_name="TAPE_EARLY_BREAK",
            seq="0",
            action=ConditionAction.INSERT,
        )
    )
    wl = await manager.refresh(now_kst=time(9, 15))
    # Condition priority=1 comes first, followed by filtered ranking symbols (005930, 005380); 000270 (50억) filtered out
    assert wl[0] == "035720"
    assert set(wl) == {"035720", "005930", "005380"}
    assert "000270" not in wl
    assert manager.using_fallback is False

    # Trade reentry provider enriches WatchlistMetadata.reentry_count
    # Score = (25B / 1B) + (6.2 * 2.0) + ((125.0 - 100.0) * 0.2) = 42.4
    meta_5380 = manager.get_symbol_metadata("005380")
    assert meta_5380 is not None
    assert meta_5380.reentry_count == 2
    assert meta_5380.score == pytest.approx(42.4)


@pytest.mark.asyncio
async def test_ranking_screener_excludes_etf_etn_spac_reit_and_non_numeric_codes() -> None:
    """ka10032 screener excludes non-6-digit codes (0091L0) and ETF/ETN/SPAC/REIT brands while keeping common stocks."""
    from tape_pilot.screener.ranking import is_excluded_instrument

    # Direct helper checks across all required brands/keywords + non-numeric codes
    excluded_samples = [
        ("0091L0", "키움ETN종목"),
        ("00593K", "삼성전자신주인수권"),
        ("122630", "KODEX 레버리지"),
        ("252670", "KODEX 200선물인버스2X"),
        ("102110", "TIGER 200"),
        ("360200", "ACE 미국S&P500"),
        ("475720", "RISE 200"),
        ("466920", "SOL 조선TOP3플러스"),
        ("449450", "PLUS K방산"),
        ("292150", "HANARO 200"),
        ("069660", "KOSEF 200"),
        ("148020", "KBSTAR 200"),
        ("456600", "TIMEFOLIO Korea플러스배당"),
        ("451540", "WOORI 200"),
        ("453810", "KIWOOM 200"),
        ("152100", "ARIRANG 200"),
        ("530036", "삼성 레버리지 WTI원유 선물 ETN"),
        ("450000", "미래에셋비전스팩4호"),
        ("395400", "SK리츠"),
    ]
    for sym, nm in excluded_samples:
        assert is_excluded_instrument(sym, nm) is True, f"Expected excluded: {sym} {nm}"

    # Common stocks (including 메리츠금융지주 which contains '리츠' inside '메리츠') must NOT be excluded!
    for sym, nm in [
        ("005930", "삼성전자"),
        ("005380", "현대차"),
        ("138040", "메리츠금융지주"),
        ("035420", "NAVER"),
    ]:
        assert is_excluded_instrument(sym, nm) is False, f"Unexpectedly excluded: {sym} {nm}"

    class _FakeMixedREST:
        async def get_trading_value_ranking(self, **kwargs: Any) -> dict[str, Any]:
            del kwargs
            return {
                "return_code": 0,
                "trde_prica_upper": [
                    {"stk_cd": "005930", "stk_nm": "삼성전자", "flu_rt": "+3.5", "trde_prica": "90000", "cntr_str": "140.0"},
                    {"stk_cd": "122630", "stk_nm": "KODEX 레버리지", "flu_rt": "+5.0", "trde_prica": "80000", "cntr_str": "150.0"},
                    {"stk_cd": "0091L0", "stk_nm": "일반명칭비숫자코드", "flu_rt": "+6.0", "trde_prica": "70000", "cntr_str": "150.0"},
                    {"stk_cd": "102110", "stk_nm": "TIGER 반도체TOP10", "flu_rt": "+4.0", "trde_prica": "60000", "cntr_str": "135.0"},
                    {"stk_cd": "450000", "stk_nm": "하나33호스팩", "flu_rt": "+7.0", "trde_prica": "30000", "cntr_str": "160.0"},
                    {"stk_cd": "138040", "stk_nm": "메리츠금융지주", "flu_rt": "+4.2", "trde_prica": "40000", "cntr_str": "135.0"},
                ],
            }

    screener = RankingRestScreener(ScreenerConfig(mode=ScreenerMode.RANKING), rest_client=_FakeMixedREST())
    cands = await screener.refresh()
    assert [c.symbol for c in cands] == ["005930", "138040"]


@pytest.mark.asyncio
async def test_fallback_marks_symbol_as_fallback_even_after_prior_inactive_condition() -> None:
    cfg = ScreenerConfig(
        mode=ScreenerMode.CONDITION,
        max_watchlist_size=3,
        fallback_watchlist=["005380"],
    )
    sub = _RecordingSubscriber()
    cond_screener = ConditionSearchScreener(cfg)
    manager = WatchlistManager(cfg, subscriber=sub, condition_screener=cond_screener)

    # 005380 enters condition then exits condition
    await cond_screener.handle_condition_event(
        ConditionEvent(
            symbol="005380",
            condition_name="TAPE_EARLY_BREAK",
            seq="0",
            action=ConditionAction.INSERT,
        )
    )
    await cond_screener.handle_condition_event(
        ConditionEvent(
            symbol="005380",
            condition_name="TAPE_EARLY_BREAK",
            seq="0",
            action=ConditionAction.DELETE,
        )
    )
    # Candidate pool is now empty -> fallback activates for 005380
    wl = await manager.reconcile([], allow_fallback=True)
    assert wl == ["005380"]
    assert manager.using_fallback is True
    meta = manager.get_symbol_metadata("005380")
    assert meta is not None
    assert meta.detection_source == "fallback"


@pytest.mark.asyncio
async def test_replay_condition_simulator_replays_events_and_jsonl(tmp_path: Path) -> None:
    cfg = ScreenerConfig(mode=ScreenerMode.CONDITION, max_watchlist_size=5)
    sub = _RecordingSubscriber()
    cond_screener = ConditionSearchScreener(cfg)
    manager = WatchlistManager(cfg, subscriber=sub, condition_screener=cond_screener)

    sample_events = build_sample_early_break_events()
    sim = ReplayConditionSimulator(sample_events, speed=0.0)
    replayed = await sim.replay(cond_screener.handle_condition_event)

    assert replayed == 4
    assert set(manager.active_watchlist) == {"005930", "000660"}
    meta_hynix = manager.get_symbol_metadata("000660")
    assert meta_hynix is not None
    assert meta_hynix.detection_source == "condition:TAPE_EARLY_BREAK"
    assert meta_hynix.reentry_count == 1

    # Also verify JSONL loading round-trip
    jsonl_path = tmp_path / "cond_events.jsonl"
    jsonl_path.write_text(
        '{"symbol": "A035420", "condition_name": "TAPE_EARLY_BREAK", "action": "I", "ts": "2026-12-23T00:05:00+00:00"}\n'
        '{"symbol": "A035420", "condition_name": "TAPE_EARLY_BREAK", "action": "D", "ts": "2026-12-23T00:06:00+00:00"}\n',
        encoding="utf-8",
    )
    sim_jsonl = ReplayConditionSimulator.from_jsonl(jsonl_path)
    assert len(sim_jsonl.events) == 2
    assert sim_jsonl.events[0].symbol == "035420"
    assert sim_jsonl.events[0].action == ConditionAction.INSERT
    assert sim_jsonl.events[1].action == ConditionAction.DELETE
