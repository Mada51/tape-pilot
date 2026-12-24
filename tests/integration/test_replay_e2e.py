"""Phase 5 E2E integration tests for synthetic replay scenarios A/B/C and TradingOrchestrator."""

from __future__ import annotations

import csv
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

import pytest

from tape_pilot.config import AppSettings, BotMode, LLMProviderType, load_strategy_config
from tape_pilot.llm_agent.client import MockLLMClient
from tape_pilot.main import TradingOrchestrator, build_arg_parser, format_replay_report
from tape_pilot.models.market import (
    ConditionAction,
    ConditionEvent,
    OrderbookLevel,
    OrderbookSnapshot,
    TradeDirection,
    TradeTick,
)
from tape_pilot.replay.scenarios import (
    build_all_scenarios,
    build_scenario_a_breakout_profit,
    build_scenario_b_fake_wash,
    build_scenario_c_false_breakout_sl,
    write_jsonl,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_KST = timezone(timedelta(hours=9))


def _make_orchestrator(
    tmp_path: Path,
    *,
    replay_path: Path,
    llm_provider: MockLLMClient | None = None,
) -> TradingOrchestrator:
    settings = AppSettings(
        _env_file=None,
        bot_mode=BotMode.REPLAY,
        llm_provider=LLMProviderType.MOCK,
        sqlite_db_path=tmp_path / "replay.db",
        replay_file_path=replay_path,
        replay_speed=0.0,
        dashboard_enabled=False,
    )
    strategy = load_strategy_config(REPO_ROOT / "config" / "strategy.yaml")
    return TradingOrchestrator(
        settings=settings,
        strategy=strategy,
        llm_provider=llm_provider or MockLLMClient(),
        enable_dashboard=False,
        replay_file_path=replay_path,
        replay_speed=0.0,
        export_dir=tmp_path / "exports",
    )


@pytest.mark.asyncio
async def test_scenario_a_breakout_trailing_profit_e2e(tmp_path: Path) -> None:
    """Scenario A: TAPE_EARLY_BREAK -> 5s warmup -> BUY -> +0.6% trailing armed -> TRAILING_STOP profit."""
    replay_file = write_jsonl(build_scenario_a_breakout_profit(), tmp_path / "scenario_a.jsonl")
    mock_llm = MockLLMClient()
    orch = _make_orchestrator(tmp_path, replay_path=replay_file, llm_provider=mock_llm)

    report = await orch.run()

    assert report.events_processed > 20
    assert report.summary.trade_count == 1
    assert report.summary.win_count == 1
    assert report.summary.win_rate_pct == pytest.approx(100.0)
    assert report.summary.total_realized_pnl_krw > 0
    assert "condition:TAPE_EARLY_BREAK" in report.summary.pnl_by_source

    assert len(report.closed_positions) == 1
    pos_row = report.closed_positions[0]
    assert pos_row["symbol"] == "005930"
    assert pos_row["exit_reason"] == "TRAILING_STOP"
    assert float(pos_row["highest_price"]) == pytest.approx(71_500.0)
    assert float(pos_row["exit_price"]) == pytest.approx(71_100.0)
    assert float(pos_row["realized_pnl_krw"]) > 0
    assert pos_row["entry_reason"]

    # CSV journal auto-exported with full trade row
    assert report.csv_export_path is not None
    assert report.csv_export_path.exists()
    with report.csv_export_path.open("r", encoding="utf-8-sig") as fp:
        csv_rows = list(csv.DictReader(fp))
    assert len(csv_rows) == 1
    assert csv_rows[0]["symbol"] == "005930"
    assert csv_rows[0]["exit_reason"] == "TRAILING_STOP"


@pytest.mark.asyncio
async def test_scenario_b_fake_bid_wall_wash_blocked_e2e(tmp_path: Path) -> None:
    """Scenario B: fake bid wall (ratio=4.5) + weak buy_ratio -> blocked by Stage-1 gate, 0 buys."""
    replay_file = write_jsonl(build_scenario_b_fake_wash(), tmp_path / "scenario_b.jsonl")
    mock_llm = MockLLMClient()
    orch = _make_orchestrator(tmp_path, replay_path=replay_file, llm_provider=mock_llm)

    report = await orch.run()

    assert report.summary.trade_count == 0
    assert report.closed_positions == []
    assert mock_llm.call_count == 0
    assert "000660" in report.block_counts_by_symbol
    assert report.block_counts_by_symbol["000660"].get("fake_bid_wall_wash", 0) >= 10


@pytest.mark.asyncio
async def test_scenario_c_false_breakout_hard_sl_0ms_e2e(tmp_path: Path) -> None:
    """Scenario C: breakout BUY -> immediate sharp dump -> PositionMonitor 0ms HARD_SL without LLM exit wait."""
    replay_file = write_jsonl(build_scenario_c_false_breakout_sl(), tmp_path / "scenario_c.jsonl")
    mock_llm = MockLLMClient()
    orch = _make_orchestrator(tmp_path, replay_path=replay_file, llm_provider=mock_llm)

    report = await orch.run()

    assert report.summary.trade_count == 1
    assert report.summary.loss_count == 1
    assert report.summary.total_realized_pnl_krw < 0
    # LLM was called ONCE for BUY entry, NEVER waited on for the HARD_SL exit!
    assert mock_llm.call_count == 1

    assert len(report.closed_positions) == 1
    pos_row = report.closed_positions[0]
    assert pos_row["symbol"] == "035420"
    assert pos_row["exit_reason"] == "HARD_SL"
    assert float(pos_row["exit_price"]) == pytest.approx(199_500.0)


@pytest.mark.asyncio
async def test_combined_all_scenarios_e2e_and_report_formatting(tmp_path: Path) -> None:
    """Combined A+B+C E2E verifies 2 closed trades (1 trailing win, 1 hard SL), 1 blocked symbol, and report text."""
    replay_file = write_jsonl(build_all_scenarios(), tmp_path / "all.jsonl")
    orch = _make_orchestrator(tmp_path, replay_path=replay_file)

    report = await orch.run()

    assert report.summary.trade_count == 2
    assert report.summary.win_count == 1
    assert report.summary.loss_count == 1
    assert report.summary.win_rate_pct == pytest.approx(50.0)
    assert len(report.decisions) == 2

    by_sym = {row["symbol"]: row for row in report.closed_positions}
    assert by_sym["005930"]["exit_reason"] == "TRAILING_STOP"
    assert by_sym["035420"]["exit_reason"] == "HARD_SL"
    assert "000660" not in by_sym
    assert report.block_counts_by_symbol["000660"]["fake_bid_wall_wash"] >= 10

    formatted = format_replay_report(report)
    assert "총 거래 수" in formatted
    assert "승률" in formatted
    assert "평균 슬리피지" in formatted
    assert "평균 LLM 지연" in formatted
    assert "condition:TAPE_EARLY_BREAK" in formatted
    assert "TRAILING_STOP" in formatted
    assert "HARD_SL" in formatted
    assert "매도벽 시장가 소화" in formatted


@pytest.mark.asyncio
async def test_pause_buys_blocks_new_entry_while_eod_housekeeping_liquidates_open(
    tmp_path: Path,
) -> None:
    """Manual pause stops new buys; 15:18 KST housekeeping triggers EOD_CLOSE market liquidation."""
    replay_file = write_jsonl(build_scenario_a_breakout_profit(), tmp_path / "scenario_a.jsonl")
    orch = _make_orchestrator(tmp_path, replay_path=replay_file)
    await orch.setup()
    try:
        # 1. Pause new buys and run Scenario A -> 0 positions opened
        assert await orch.toggle_pause_buys(True) is True
        await orch._run_replay()
        assert orch.position_monitor.positions == {}
        summary_paused = await orch.repository.get_daily_summary()
        assert summary_paused.trade_count == 0

        # 2. Resume buys, open a position directly via broker/monitor, then fire 15:18 KST housekeeping
        assert await orch.toggle_pause_buys(False) is False
        t_open = datetime(2026, 12, 23, 15, 10, 0, tzinfo=_KST)
        await orch.handle_condition(
            ConditionEvent(
                symbol="A005930",
                condition_name="TAPE_EARLY_BREAK",
                seq="0",
                action=ConditionAction.INSERT,
                timestamp=t_open,
            )
        )
        await orch.handle_orderbook(
            OrderbookSnapshot(
                symbol="005930",
                bids=[OrderbookLevel(price=70_500, quantity=5_000)],
                asks=[OrderbookLevel(price=70_600, quantity=5_000)],
                timestamp=t_open,
            )
        )
        await orch.handle_trade(
            TradeTick(
                symbol="005930",
                price=70_500,
                volume=100,
                direction=TradeDirection.BUY,
                timestamp=t_open,
            )
        )
        pos = orch.position_monitor.open_position(
            symbol="005930",
            quantity=10,
            entry_avg_price=70_500.0,
            detection_source="condition:TAPE_EARLY_BREAK",
            opened_at=t_open,
        )
        pos.position_id = await orch.repository.open_position(pos)

        # Trigger 15:18 KST housekeeping tick -> EOD_CLOSE market sell executes immediately
        await orch.run_housekeeping_tick(
            now_utc=datetime(2026, 12, 23, 15, 18, 0, tzinfo=_KST),
            now_kst=time(15, 18),
        )
        assert orch.position_monitor.positions == {}
        rows = await orch.repository.get_daily_journal_rows(trade_date="2026-12-23")
        assert len(rows) == 1
        assert rows[0]["exit_reason"] == "EOD_CLOSE"
    finally:
        await orch.shutdown()


def test_cli_arg_parser_flags() -> None:
    parser = build_arg_parser()
    args = parser.parse_args(
        ["--mode", "replay", "--speed", "max", "--no-dashboard", "--record"]
    )
    assert args.mode == "replay"
    assert args.speed == 0.0
    assert args.dashboard is False
    assert args.record is True

    args_fast = parser.parse_args(["--mode", "paper", "--speed", "10.0", "--dashboard"])
    assert args_fast.mode == "paper"
    assert args_fast.speed == pytest.approx(10.0)
    assert args_fast.dashboard is True
