"""Integration tests for PR #11: blocked_signals throttling, EOD JSON reports, analytics, timeline, optimizer runner, and Basic Auth."""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import io
import json
import sqlite3
import sys
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from tape_pilot.config import AppSettings, BotMode, LLMProviderType, load_strategy_config
from tape_pilot.dashboard.app import create_dashboard_app
from tape_pilot.dashboard.optimizer_runner import OptimizerJobManager
from tape_pilot.dashboard.state import DashboardStateStore
from tape_pilot.llm_agent.client import MockLLMClient
from tape_pilot.main import TradingOrchestrator
from tape_pilot.models.market import (
    CandleFeatures,
    ConditionAction,
    ConditionEvent,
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
from tape_pilot.replay.scenarios import generate_default_replay_files
from tape_pilot.storage.database import _SCHEMA_STATEMENTS

REPO_ROOT = Path(__file__).resolve().parents[2]
_KST = timezone(timedelta(hours=9))


def _basic_header(user: str, password: str) -> dict[str, str]:
    token = base64.b64encode(f"{user}:{password}".encode()).decode("ascii")
    return {"Authorization": f"Basic {token}"}


def _make_snapshot(symbol: str, ts: datetime, *, source: str = "fallback") -> FeatureSnapshot:
    return FeatureSnapshot(
        symbol=symbol,
        timestamp=ts,
        orderbook=OrderbookFeatures(
            best_bid=70000,
            best_ask=70100,
            bid_total_5=5000,
            ask_total_5=4000,
            bid_ask_ratio_5=1.25,
            spread_ticks=1,
        ),
        trade_flow=TradeFlowFeatures(
            tick_count_10s=10,
            buy_vol_ratio_10s=0.65,
            exec_strength_10s=140.0,
        ),
        price_context=PriceContextFeatures(
            last_price=70100,
            vwap=70000.0,
            vwap_deviation_pct=0.14,
        ),
        detection_source=source,
    )


def _seed_analytics_db(db_path: Path, *, ref_kst: datetime) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        for ddl in _SCHEMA_STATEMENTS:
            conn.execute(ddl)

        # Position 1 (condition:TAPE_EARLY_BREAK, win, closed 1h ago)
        p1_open = (ref_kst - timedelta(minutes=70)).astimezone(UTC)
        p1_close = (ref_kst - timedelta(minutes=65)).astimezone(UTC)
        conn.execute(
            """
            INSERT INTO positions (
                id, symbol, detection_source, entry_price, qty, highest_price, tp_pct, sl_pct,
                exit_price, exit_reason, realized_pnl_krw, realized_pnl_pct, status, opened_at, closed_at
            ) VALUES (1, '005930', 'condition:TAPE_EARLY_BREAK', 70000, 10, 71200, 1.5, 0.8,
                71000, 'TRAILING_STOP', 8500.0, 1.21, 'CLOSED', ?, ?)
            """,
            (p1_open.isoformat(), p1_close.isoformat()),
        )

        # Position 2 (ranking:top_value, loss, closed 20m ago -> newest)
        p2_open = (ref_kst - timedelta(minutes=25)).astimezone(UTC)
        p2_close = (ref_kst - timedelta(minutes=20)).astimezone(UTC)
        conn.execute(
            """
            INSERT INTO positions (
                id, symbol, detection_source, entry_price, qty, highest_price, tp_pct, sl_pct,
                exit_price, exit_reason, realized_pnl_krw, realized_pnl_pct, status, opened_at, closed_at
            ) VALUES (2, '000660', 'ranking:top_value', 180000, 5, 180500, 1.5, 0.8,
                178500, 'HARD_SL', -9400.0, -1.04, 'CLOSED', ?, ?)
            """,
            (p2_open.isoformat(), p2_close.isoformat()),
        )

        # Position 3 (old: 20 days ago -> excluded from days=7, included in days=30)
        p3_open = (ref_kst - timedelta(days=20, minutes=5)).astimezone(UTC)
        p3_close = (ref_kst - timedelta(days=20)).astimezone(UTC)
        conn.execute(
            """
            INSERT INTO positions (
                id, symbol, detection_source, entry_price, qty, highest_price, tp_pct, sl_pct,
                exit_price, exit_reason, realized_pnl_krw, realized_pnl_pct, status, opened_at, closed_at
            ) VALUES (3, '035420', 'condition:TAPE_EARLY_BREAK', 200000, 5, 202000, 1.5, 0.8,
                201500, 'HARD_TP', 5400.0, 0.54, 'CLOSED', ?, ?)
            """,
            (p3_open.isoformat(), p3_close.isoformat()),
        )

        # LLM decisions for Position 1 (005930):
        #   -120s (OUTSIDE window, MUST be excluded)
        #   -30s (BEFORE_ENTRY, included)
        #   +120s (DURING_HOLD, included)
        #   closed +15s (AFTER_EXIT, included)
        #   closed +90s (OUTSIDE window, MUST be excluded)
        snap_entry = json.dumps(
            {
                "px": {"last": 70000, "vwap_gap_pct": 0.42},
                "flow": {"buy_ratio_10s": 0.72, "str_10s": 162.5},
                "ob": {"bid_ask_ratio_5": 0.88, "spread_ticks": 1},
            }
        )
        snap_hold = json.dumps(
            {
                "px": {"last": 70900, "vwap_gap_pct": 1.15},
                "flow": {"buy_ratio_10s": 0.58, "str_10s": 134.0},
                "ob": {"bid_ask_ratio_5": 1.10, "spread_ticks": 1},
            }
        )
        decision_rows = [
            (p1_open - timedelta(seconds=120), "005930", "ENTRY_MOMENTUM", "HOLD", 0.45, "too early", 0, snap_entry),
            (p1_open - timedelta(seconds=30), "005930", "ENTRY_FAST_TRACK", "BUY", 0.84, "돌파 매수", 1, snap_entry),
            (p1_open + timedelta(seconds=120), "005930", "POSITION_PERIODIC", "HOLD", 0.68, "추세 유지", 0, snap_hold),
            (p1_close + timedelta(seconds=15), "005930", "POSITION_SELL_SURGE", "SELL", 0.79, "청산 후 점검", 1, snap_hold),
            (p1_close + timedelta(seconds=90), "005930", "ENTRY_MOMENTUM", "HOLD", 0.40, "too late", 0, snap_hold),
            # Other symbol inside time window -> MUST be excluded
            (p1_open + timedelta(seconds=10), "000660", "ENTRY_MOMENTUM", "BUY", 0.77, "other sym", 1, snap_entry),
        ]
        for dt, sym, trig, act, conf, reason, approved, snap_json in decision_rows:
            conn.execute(
                """
                INSERT INTO llm_decisions (
                    created_at, mode, symbol, detection_source, detected_elapsed_sec,
                    trigger_type, input_snapshot_json, decision_json, action, confidence,
                    reason, provider, model, latency_ms, is_fallback, risk_approved
                ) VALUES (?, 'paper', ?, 'condition:TAPE_EARLY_BREAK', 10.0,
                    ?, ?, '{}', ?, ?, ?, 'gemini', 'gemini-helium', 1200.0, 0, ?)
                """,
                (dt.isoformat(), sym, trig, snap_json, act, conf, reason, approved),
            )

        # Fill for Position 1
        conn.execute(
            """
            INSERT INTO orders (
                internal_order_id, broker_order_no, symbol, side, order_type, qty, price,
                filled_qty, avg_fill_price, expected_price, status, created_at, updated_at
            ) VALUES ('ord_t1', 'B1', '005930', 'BUY', 'MARKET', 10, 0, 10, 70000, 70000,
                'FILLED', ?, ?)
            """,
            (p1_open.isoformat(), p1_open.isoformat()),
        )
        conn.execute(
            """
            INSERT INTO fills (
                order_id, symbol, side, fill_price, fill_qty, expected_price,
                slippage_bps, fee_krw, tax_krw, filled_at
            ) VALUES ('ord_t1', '005930', 'BUY', 70000, 10, 70000, 0.0, 105.0, 0.0, ?)
            """,
            (p1_open.isoformat(),),
        )

        # 12 distinct blocked_signals keys (ensure Top 10 cap works)
        for i in range(12):
            key = f"block_reason_{i:02d}"
            repeat = 15 - i
            for _ in range(repeat):
                conn.execute(
                    """
                    INSERT INTO blocked_signals (
                        created_at, mode, symbol, detection_source, block_key, block_reason,
                        last_price, vwap_gap_pct, buy_ratio_10s, exec_strength_10s
                    ) VALUES (?, 'paper', '005930', 'condition:TAPE_EARLY_BREAK', ?, ?, 70100, 0.5, 0.45, 110.0)
                    """,
                    ((ref_kst - timedelta(minutes=30)).astimezone(UTC).isoformat(), key, f"{key}(detail)"),
                )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. blocked_signals After-Hours Skip & 60s TTL Deduplication Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_blocked_signals_skips_after_hours_and_throttles_60s_ttl(tmp_path: Path) -> None:
    db_path = tmp_path / "throttle.db"
    settings = AppSettings(
        _env_file=None,
        bot_mode=BotMode.REPLAY,
        llm_provider=LLMProviderType.MOCK,
        sqlite_db_path=db_path,
        dashboard_enabled=False,
    )
    strategy = load_strategy_config(REPO_ROOT / "config" / "strategy.yaml")
    assert strategy.telemetry.blocked_signal_sample_interval_sec == pytest.approx(60.0)
    assert strategy.telemetry.skip_after_hours_blocked_signals is True

    orch = TradingOrchestrator(
        settings=settings,
        strategy=strategy,
        llm_provider=MockLLMClient(),
        enable_dashboard=False,
        export_dir=tmp_path / "exports",
    )
    await orch.setup()
    try:
        # After-hours (08:45 KST & 16:05 KST) -> MUST write 0 rows
        pre_market = datetime(2026, 12, 24, 8, 45, 0, tzinfo=_KST)
        after_hours = datetime(2026, 12, 24, 16, 5, 0, tzinfo=_KST)
        await orch._maybe_record_blocked_signal(
            snapshot=_make_snapshot("005930", pre_market, source="fallback"),
            block_key="fallback_trading_disabled",
            block_reason="fallback_trading_disabled(detection_source=fallback)",
            now=pre_market,
        )
        await orch._maybe_record_blocked_signal(
            snapshot=_make_snapshot("005930", after_hours, source="fallback"),
            block_key="fallback_trading_disabled",
            block_reason="fallback_trading_disabled(detection_source=fallback)",
            now=after_hours,
        )
        assert await orch.repository.get_blocked_signals(limit=50) == []

        # Regular hours (09:10 KST): 60s TTL per (symbol, block_key)
        t0 = datetime(2026, 12, 24, 9, 10, 0, tzinfo=_KST)
        for offset_sec, sym, key in (
            (0, "005930", "vwap_gap_out_of_range"),      # SAVE #1
            (10, "005930", "vwap_gap_out_of_range"),     # THROTTLED (10s < 60s)
            (10, "005930", "market_regime_risk_off"),    # SAVE #2 (different key)
            (10, "000660", "vwap_gap_out_of_range"),     # SAVE #3 (different symbol)
            (59, "005930", "vwap_gap_out_of_range"),     # THROTTLED (59s < 60s)
            (60, "005930", "vwap_gap_out_of_range"),     # SAVE #4 (60s >= 60s)
        ):
            ts = t0 + timedelta(seconds=offset_sec)
            await orch._maybe_record_blocked_signal(
                snapshot=_make_snapshot(sym, ts, source="condition:TAPE_EARLY_BREAK"),
                block_key=key,
                block_reason=f"{key}(t={offset_sec})",
                now=ts,
            )

        rows = await orch.repository.get_blocked_signals(limit=50)
        assert len(rows) == 4
        saved_keys = [(r["symbol"], r["block_key"], r["block_reason"]) for r in rows]
        assert ("005930", "vwap_gap_out_of_range", "vwap_gap_out_of_range(t=0)") in saved_keys
        assert ("005930", "market_regime_risk_off", "market_regime_risk_off(t=10)") in saved_keys
        assert ("000660", "vwap_gap_out_of_range", "vwap_gap_out_of_range(t=10)") in saved_keys
        assert ("005930", "vwap_gap_out_of_range", "vwap_gap_out_of_range(t=60)") in saved_keys
    finally:
        await orch.shutdown(export_csv=False, collect_report=False)


# ---------------------------------------------------------------------------
# 2. Structured EOD JSON Co-Save, /api/reports, Legacy Fallback & Path Traversal Guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_eod_json_cosave_reports_api_legacy_fallback_and_path_traversal_guard(
    tmp_path: Path,
) -> None:
    spec = importlib.util.spec_from_file_location(
        "run_eod_optimizer_pr11", REPO_ROOT / "scripts" / "run_eod_optimizer.py"
    )
    assert spec and spec.loader
    cli_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = cli_mod
    spec.loader.exec_module(cli_mod)

    db_path = tmp_path / "eod.db"
    _seed_analytics_db(db_path, ref_kst=datetime.now(_KST))

    replay_dir = tmp_path / "replays"
    generated = generate_default_replay_files(replay_dir)
    sample_text = generated["all"].read_text(encoding="utf-8")
    (replay_dir / "tape_20261222_090500.jsonl").write_text(sample_text, encoding="utf-8")
    (replay_dir / "tape_20261223_090500.jsonl").write_text(sample_text, encoding="utf-8")

    report_dir = tmp_path / "reports"
    res = await cli_mod.run_eod_pipeline(
        db_path=db_path,
        strategy_config_path=REPO_ROOT / "config" / "strategy.yaml",
        replay_dir=replay_dir,
        report_dir=report_dir,
        regression_file=generated["all"],
        provider="mock",
        dry_run=True,
        settings=AppSettings(_env_file=None),
        out=io.StringIO(),
        progress_out=io.StringIO(),
    )

    assert res.report_path.exists()
    assert res.json_report_path is not None and res.json_report_path.exists()
    assert res.report_path.stem == res.json_report_path.stem
    payload = json.loads(res.json_report_path.read_text(encoding="utf-8"))
    assert payload["report_id"] == res.report_path.stem
    assert payload["verdict"] in ("ACCEPTED", "NO_CHANGE")
    for breakdown_key in (
        "exit_reason",
        "trigger_type",
        "detection_source",
        "market_regime",
        "is_3m_uptrend",
        "program_delta_5m_krw",
    ):
        assert breakdown_key in payload["breakdowns"]
    assert "baseline" in payload["ab_comparison"]
    assert len(payload["ab_comparison"]["candidates"]) == 3
    assert any(c.get("yaml_diff") for c in payload["ab_comparison"]["candidates"])

    # Also plant a legacy `.md`-only report (older than current timestamp)
    legacy_md = report_dir / "eod_20261224_1713.md"
    legacy_md.write_text(
        "\n".join(
            [
                "# Tape-Pilot EOD 자가 개선 리포트 (2026-12-24 17:13:00 KST)",
                "- **최종 판정**: `NO_CHANGE` (all_candidates_rejected_by_acceptance_gate)",
                "- **제안 모델**: `gemini/gemini-4-neon`",
                "| 총 거래 수 | 5건 (승 2 / 패 3) |",
                "| 승률 | 40.00% |",
                "| Gross 손익 (비용 차감 전) | +3,500원 |",
                "| Net 손익 (수수료·세금 차감 후) | -4,200원 |",
                "| 평균 보유시간 | 55.2초 |",
                "| 최대낙폭 (MDD) | 0.42% (42,000원) |",
                "| Stage-1 차단 시그널 | 12건 |",
            ]
        ),
        encoding="utf-8",
    )

    store = DashboardStateStore()
    app = create_dashboard_app(store, db_path=db_path, report_dir=report_dir)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_list = await client.get("/api/reports")
        assert r_list.status_code == 200
        items = r_list.json()["reports"]
        ids = [item["report_id"] for item in items]
        assert res.report_path.stem in ids
        assert "eod_20261224_1713" in ids
        assert ids == sorted(ids, reverse=True)

        # Structured report
        r_struct = await client.get(f"/api/reports/{res.report_path.stem}")
        assert r_struct.status_code == 200
        detail_s = r_struct.json()
        assert detail_s["has_json"] is True
        assert detail_s["data"]["ab_comparison"]["baseline"]["train"] is not None

        # Legacy `.md`-only fallback
        r_legacy = await client.get("/api/reports/eod_20261224_1713")
        assert r_legacy.status_code == 200
        detail_l = r_legacy.json()
        assert detail_l["has_json"] is False
        assert detail_l["data"]["is_legacy_markdown_fallback"] is True
        assert detail_l["data"]["kpi"]["total_trades"] == 5
        assert detail_l["data"]["kpi"]["net_pnl_krw"] == -4200.0
        assert "eod_20261224_1713" not in detail_l["data"]["kpi"]["db_path"]

        # Missing valid report_id -> 404
        assert (await client.get("/api/reports/eod_20990101_0000")).status_code == 404

        # Path traversal & invalid report_id -> direct validator rejects, HTTP returns 400 (or 404 if client resolves dot-segments)
        from tape_pilot.dashboard.reports import validate_report_id

        for bad_raw in (
            "../../etc/passwd",
            "eod_20261224_1713/../../secret",
            "../strategy.yaml",
            "random_file",
            "eod_20261224_1713.md",
        ):
            with pytest.raises(ValueError):
                validate_report_id(bad_raw)

        for bad_id in (
            "..%2F..%2Fetc%2Fpasswd",
            "eod_20261224_1713%2F..%2F..%2Fsecret",
            "%2E%2E%2Fstrategy.yaml",
            "random_file",
            "eod_20261224_1713.md",
        ):
            r_bad = await client.get(f"/api/reports/{bad_id}")
            assert r_bad.status_code == 400, f"Expected 400 for {bad_id!r}, got {r_bad.status_code}"

        # Unencoded dot-segments normalized by httpx to /api/secret also never read reports
        r_dot = await client.get("/api/reports/eod_20261224_1713/../../secret")
        assert r_dot.status_code in (400, 404)


# ---------------------------------------------------------------------------
# 3. Enriched /api/state Multi-Factor & Dual-Client Fields
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_api_state_exposes_multifactor_candles_supply_regime_and_dual_client(
    tmp_path: Path,
) -> None:
    settings = AppSettings(
        _env_file=None,
        bot_mode=BotMode.REPLAY,
        llm_provider=LLMProviderType.MOCK,
        sqlite_db_path=tmp_path / "state.db",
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
    await orch.setup()
    try:
        ts = datetime(2026, 12, 24, 9, 15, 0, tzinfo=_KST)
        await orch.handle_condition(
            ConditionEvent(
                symbol="005930",
                condition_name="TAPE_EARLY_BREAK",
                seq="101",
                action=ConditionAction.INSERT,
                timestamp=ts,
            )
        )
        await orch.handle_orderbook(
            OrderbookSnapshot(
                symbol="005930",
                bids=[OrderbookLevel(price=70_000, quantity=5000)],
                asks=[OrderbookLevel(price=70_100, quantity=4000)],
                timestamp=ts,
            )
        )
        await orch.handle_trade(
            TradeTick(
                symbol="005930",
                price=70_100,
                volume=100,
                direction=TradeDirection.BUY,
                timestamp=ts,
            )
        )
        assert orch.regime_tracker is not None and orch.supply_cache is not None
        orch.regime_tracker.ingest_snapshot(
            MarketRegimeSnapshot(
                regime=MarketRegimeState.RISK_ON,
                source="ka20001:201",
                index_value=362.5,
                regime_5m_change_pct=0.32,
                regime_day_change_pct=1.10,
                updated_at=ts,
            )
        )
        orch.supply_cache.ingest_snapshot(
            ProgramSupplySnapshot(
                symbol="005930",
                status=SupplyStatus.AVAILABLE,
                source="ka90008",
                program_net_buy_krw=3_200_000_000,
                non_arb_net_buy_krw=2_800_000_000,
                program_delta_5m_krw=450_000_000,
                updated_at=ts,
            )
        )
        await orch._refresh_dashboard_state(emit=False)
        assert orch._format_candle_1m_summary(
            CandleFeatures(bars_1m_count=2, last_1m_body_pct=0.35, last_1m_upper_wick_ratio=0.20)
        ) == "몸통 +0.35% · 윗꼬리 20%"

        transport = httpx.ASGITransport(app=orch.dashboard_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            state = (await client.get("/api/state")).json()

        st = state["status"]
        assert st["market_regime"] == "RISK_ON"
        assert st["market_regime_5m_pct"] == pytest.approx(0.32)
        assert "market_data_source" in st
        assert "execution_backend" in st
        assert "total_equity_krw" in st

        row = state["watchlist"][0]
        assert row["symbol"] == "005930"
        assert row["detection_source"] == "condition:TAPE_EARLY_BREAK"
        assert "is_3m_uptrend" in row
        assert row["candle_1m_summary"]
        assert row["program_net_buy_krw"] == 3_200_000_000
        assert row["program_delta_5m_krw"] == 450_000_000
    finally:
        await orch.shutdown(export_csv=False, collect_report=False)


# ---------------------------------------------------------------------------
# 4. /api/analytics & /api/positions/{id}/timeline Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_analytics_and_position_timeline_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "analytics.db"
    ref_kst = datetime.now(_KST)
    _seed_analytics_db(db_path, ref_kst=ref_kst)

    app = create_dashboard_app(DashboardStateStore(), db_path=db_path, report_dir=tmp_path / "reports")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # days=7 excludes 20-day-old position #3
        r7 = await client.get("/api/analytics?days=7")
        assert r7.status_code == 200
        a7 = r7.json()
        assert a7["summary"]["total_trades"] == 2
        assert a7["summary"]["net_pnl_krw"] == pytest.approx(-900.0)
        assert [p["id"] for p in a7["recent_positions"]] == [2, 1]  # newest first
        groups = {g["source_category"]: g for g in a7["by_source_group"]}
        assert groups["condition"]["trade_count"] == 1
        assert groups["ranking"]["trade_count"] == 1
        exits = {e["exit_reason"]: e for e in a7["by_exit_reason"]}
        assert set(exits.keys()) == {"TRAILING_STOP", "HARD_SL"}
        # Top 10 cap enforced on 12 blocked keys
        assert len(a7["top_blocked_signals"]) == 10
        assert a7["top_blocked_signals"][0]["block_key"] == "block_reason_00"
        assert a7["top_blocked_signals"][0]["count"] == 15

        # days=30 includes old position #3
        r30 = await client.get("/api/analytics?days=30")
        assert r30.status_code == 200
        assert r30.json()["summary"]["total_trades"] == 3

        # Timeline for position #1: ONLY [-60s, +30s] of same symbol
        r_tl = await client.get("/api/positions/1/timeline")
        assert r_tl.status_code == 200
        tl = r_tl.json()
        assert tl["position"]["symbol"] == "005930"
        decs = tl["decisions"]
        assert [d["reason"] for d in decs] == ["돌파 매수", "추세 유지", "청산 후 점검"]
        assert [d["phase"] for d in decs] == ["BEFORE_ENTRY", "DURING_HOLD", "AFTER_EXIT"]
        assert decs[0]["snapshot_metrics"]["vwap_gap_pct"] == pytest.approx(0.42)
        assert decs[0]["snapshot_metrics"]["buy_ratio_10s"] == pytest.approx(0.72)
        assert decs[0]["snapshot_metrics"]["str_10s"] == pytest.approx(162.5)
        assert decs[0]["snapshot_metrics"]["bid_ask_ratio_5"] == pytest.approx(0.88)
        assert len(tl["fills"]) == 1

        # Missing position -> 404
        assert (await client.get("/api/positions/9999/timeline")).status_code == 404


# ---------------------------------------------------------------------------
# 5. Background Optimizer Runner (/api/optimizer/run & /status) Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_optimizer_runner_lock_status_and_200_line_log_cap(tmp_path: Path) -> None:
    gate = asyncio.Event()

    class _FakeStdout:
        def __init__(self, lines: list[bytes]) -> None:
            self._lines = list(lines)

        async def readline(self) -> bytes:
            await gate.wait()
            if not self._lines:
                return b""
            return self._lines.pop(0)

    class _FakeProc:
        def __init__(self) -> None:
            self.returncode: int | None = None
            lines = [f"[log] line {i}\n".encode() for i in range(230)]
            lines.append(b"[4/4] report saved eod_20261224_1800.md\n")
            self.stdout = _FakeStdout(lines)

        async def wait(self) -> int:
            self.returncode = 0
            return 0

        def terminate(self) -> None:
            self.returncode = -15

    async def _fake_exec(*cmd: Any, **kwargs: Any) -> _FakeProc:
        del cmd, kwargs
        return _FakeProc()

    manager = OptimizerJobManager(
        db_path=tmp_path / "opt.db",
        report_dir=tmp_path / "reports",
        subprocess_factory=_fake_exec,
    )
    app = create_dashboard_app(
        DashboardStateStore(),
        db_path=tmp_path / "opt.db",
        report_dir=tmp_path / "reports",
        optimizer_manager=manager,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.get("/api/optimizer/status")).json()["status"] == "idle"

        r_start = await client.post("/api/optimizer/run", json={"dry_run": True, "provider": "mock", "max_files": 2})
        assert r_start.status_code == 202
        assert r_start.json()["status"] == "running"

        # Duplicate concurrent request MUST return 409 Conflict
        r_dup = await client.post("/api/optimizer/run", json={"dry_run": True, "provider": "mock"})
        assert r_dup.status_code == 409

        # Let fake subprocess emit 231 lines and exit 0
        gate.set()
        for _ in range(50):
            st = (await client.get("/api/optimizer/status")).json()
            if st["status"] == "done":
                break
            await asyncio.sleep(0.01)
        assert st["status"] == "done"
        assert st["exit_code"] == 0
        assert st["latest_report_id"] == "eod_20261224_1800"
        assert len(st["logs"]) == 200
        assert st["logs"][-1].endswith("eod_20261224_1800.md")


# ---------------------------------------------------------------------------
# 6. Optional HTTP Basic Auth ON / OFF Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dashboard_optional_http_basic_auth_on_and_off(tmp_path: Path) -> None:
    report_dir = tmp_path / "reports"
    report_dir.mkdir()

    # OFF when blank or only one of username/password is set
    for user, pw in (("", ""), ("admin", ""), ("", "secret")):
        app_open = create_dashboard_app(
            DashboardStateStore(),
            report_dir=report_dir,
            basic_auth_username=user,
            basic_auth_password=pw,
        )
        assert app_open.state.basic_auth_enabled is False
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_open), base_url="http://test"
        ) as client:
            assert (await client.get("/api/state")).status_code == 200
            assert (await client.get("/api/reports")).status_code == 200

    # ON when BOTH are set
    app_auth = create_dashboard_app(
        DashboardStateStore(),
        db_path=tmp_path / "none.db",
        report_dir=report_dir,
        basic_auth_username="pilot",
        basic_auth_password="s3cr3t-password",
    )
    assert app_auth.state.basic_auth_enabled is True
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_auth), base_url="http://test"
    ) as client:
        r_no_auth = await client.get("/api/state")
        assert r_no_auth.status_code == 401
        assert "Basic" in r_no_auth.headers.get("www-authenticate", "")

        r_bad_auth = await client.get("/api/reports", headers=_basic_header("pilot", "wrong"))
        assert r_bad_auth.status_code == 401

        r_ok_html = await client.get("/", headers=_basic_header("pilot", "s3cr3t-password"))
        assert r_ok_html.status_code == 200
        assert "EOD AI 복기" in r_ok_html.text

        r_ok_state = await client.get("/api/state", headers=_basic_header("pilot", "s3cr3t-password"))
        assert r_ok_state.status_code == 200

        r_ok_analytics = await client.get(
            "/api/analytics?days=7", headers=_basic_header("pilot", "s3cr3t-password")
        )
        assert r_ok_analytics.status_code == 200


# ---------------------------------------------------------------------------
# 7. Timeline Drawer Default Hidden CSS, Close Handlers & Static No-Cache
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_timeline_drawer_hidden_by_default_close_handlers_and_no_cache_headers(
    tmp_path: Path,
) -> None:
    app = create_dashboard_app(DashboardStateStore(), report_dir=tmp_path / "reports")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        r_html = await client.get("/")
        r_css = await client.get("/static/style.css")
        r_js = await client.get("/static/app.js")

    for resp in (r_html, r_css, r_js):
        assert resp.status_code == 200
        assert resp.headers.get("cache-control") == "no-cache"

    html = r_html.text
    assert 'id="timeline-backdrop" class="drawer-backdrop hidden" hidden aria-hidden="true"' in html
    assert 'id="timeline-drawer" class="timeline-drawer hidden" hidden role="dialog"' in html
    assert "is-open" not in html

    css = r_css.text
    assert "[hidden]" in css
    assert "display: none !important;" in css
    assert ".drawer-backdrop.is-open" in css
    assert ".timeline-drawer.is-open" in css
    # Both backdrop and drawer must default to display: none when closed
    backdrop_block = css.split(".drawer-backdrop {", 1)[1].split("}", 1)[0]
    drawer_block = css.split(".timeline-drawer {", 1)[1].split("}", 1)[0]
    assert "display: none;" in backdrop_block
    assert "display: none;" in drawer_block
    assert "display: flex;" not in drawer_block
    assert ".timeline-drawer.is-open {\n  display: flex;" in css
    assert ".drawer-backdrop.is-open {\n  display: block;" in css

    js = r_js.text
    assert "function openTimelineDrawer()" in js
    assert "function closeTimelineDrawer()" in js
    assert "is-open" in js
    assert "el.btnCloseTimeline" in js
    assert "el.timelineBackdrop" in js
    assert '"Escape"' in js
    assert "closeTimelineDrawer();" in js

