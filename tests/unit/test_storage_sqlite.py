"""Unit tests for Raw SQL SQLite Database (WAL, FK, explicit transactions), TradeRepository, and CSV exporter."""

from __future__ import annotations

import csv
from datetime import UTC, datetime, timedelta
from pathlib import Path

import aiosqlite
import pytest

from tape_pilot.llm_agent.client import LLMResult, LLMTokenUsage
from tape_pilot.models import (
    ActionType,
    CloseReason,
    FillEvent,
    LLMDecision,
    OrderRecord,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    PositionState,
)
from tape_pilot.storage import (
    JOURNAL_CSV_COLUMNS,
    Database,
    TradeRepository,
    export_daily_journal_csv,
)


@pytest.mark.asyncio
async def test_database_enables_wal_foreign_keys_and_rolls_back_explicit_transactions(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "tape_pilot.db"
    async with Database(db_file) as db:
        cur_wal = await db.connection.execute("PRAGMA journal_mode;")
        wal_row = await cur_wal.fetchone()
        assert wal_row is not None and str(wal_row[0]).lower() == "wal"

        cur_fk = await db.connection.execute("PRAGMA foreign_keys;")
        fk_row = await cur_fk.fetchone()
        assert fk_row is not None and int(fk_row[0]) == 1

        # Explicit transaction rollback leaves zero committed rows on exception
        with pytest.raises(RuntimeError, match="abort_tx"):
            async with db.transaction() as tx:
                await tx.execute(
                    """
                    INSERT INTO positions (
                        symbol, detection_source, entry_price, qty, highest_price,
                        tp_pct, sl_pct, status, opened_at
                    ) VALUES ('005930', 'condition:TAPE_EARLY_BREAK', 70000, 10, 70000, 1.5, 0.8, 'OPEN', '2026-12-23T00:05:00+00:00')
                    """
                )
                raise RuntimeError("abort_tx")

        cur_cnt = await db.connection.execute("SELECT COUNT(*) FROM positions")
        cnt_row = await cur_cnt.fetchone()
        assert cnt_row is not None and int(cnt_row[0]) == 0

        # Foreign key enforcement rejects orphan fill referencing nonexistent order_id
        with pytest.raises(aiosqlite.IntegrityError):
            async with db.transaction() as tx:
                await tx.execute(
                    """
                    INSERT INTO fills (
                        order_id, symbol, side, fill_price, fill_qty, expected_price,
                        slippage_bps, fee_krw, tax_krw, filled_at
                    ) VALUES ('missing_ord', '005930', 'BUY', 70000, 1, 70000, 0.0, 0.0, 0.0, '2026-12-23T00:05:00+00:00')
                    """
                )


@pytest.mark.asyncio
async def test_repository_full_lifecycle_summary_by_source_and_csv_export(tmp_path: Path) -> None:
    db_file = tmp_path / "trades.db"
    t0 = datetime(2026, 12, 23, 0, 5, 0, tzinfo=UTC)

    async with Database(db_file) as db:
        repo = TradeRepository(db)

        # 1. Record approved BUY decision (condition:TAPE_EARLY_BREAK) and rejected decision (fallback)
        dec_buy_id = await repo.insert_decision(
            mode="replay",
            symbol="A005930",
            detection_source="condition:TAPE_EARLY_BREAK",
            detected_elapsed_sec=18.5,
            trigger_type="ENTRY_FAST_TRACK",
            input_snapshot={"sym": "005930", "ob": {"spread_ticks": 1}},
            llm_result=LLMResult(
                decision=LLMDecision(
                    action=ActionType.BUY,
                    confidence=0.82,
                    order_type=OrderType.MARKET,
                    limit_price=0,
                    allocation_pct=0.2,
                    take_profit_pct=1.5,
                    stop_loss_pct=0.8,
                    reason="매도벽 시장가 소화 및 돌파 가속",
                ),
                provider="gemini",
                model="gemini-helium",
                latency_ms=420.0,
                usage=LLMTokenUsage(prompt_tokens=300, completion_tokens=45, total_tokens=345),
            ),
            risk_approved=True,
            risk_reject_reason=None,
            created_at=t0,
        )
        await repo.insert_decision(
            mode="replay",
            symbol="000660",
            detection_source="fallback",
            detected_elapsed_sec=40.0,
            trigger_type="ENTRY_MOMENTUM",
            input_snapshot={"sym": "000660"},
            llm_result=LLMResult(
                decision=LLMDecision.safe_hold("fallback: timeout after 3.00s"),
                provider="gemini",
                model="gemini-helium",
                latency_ms=3000.0,
                is_fallback=True,
            ),
            risk_approved=False,
            risk_reject_reason="action_hold",
            created_at=t0 + timedelta(seconds=10),
        )

        # 2. Record order + fill atomically (slippage +10 bps on BUY, +20 bps on SELL)
        buy_order = OrderRecord(
            order_id="ord_buy_1",
            kiwoom_ord_no="K-1",
            decision_id=dec_buy_id,
            symbol="005930",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            req_price=0,
            req_qty=10,
            filled_qty=10,
            avg_fill_price=70_070.0,
            expected_price=70_000,
            status=OrderStatus.FILLED,
            created_at=t0 + timedelta(seconds=1),
            updated_at=t0 + timedelta(seconds=1),
        )
        await repo.record_fill_and_update_order(
            buy_order,
            FillEvent(
                kiwoom_ord_no="K-1",
                order_id="ord_buy_1",
                symbol="005930",
                side=OrderSide.BUY,
                exec_price=70_070,
                exec_qty=10,
                expected_price=70_000,
                slippage_bps=10.0,
                fee_krw=105.11,
                tax_krw=0.0,
                timestamp=t0 + timedelta(seconds=1),
            ),
        )

        sell_order = OrderRecord(
            order_id="ord_sell_1",
            kiwoom_ord_no="K-2",
            symbol="005930",
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            req_price=0,
            req_qty=10,
            filled_qty=10,
            avg_fill_price=71_200.0,
            expected_price=71_343,
            status=OrderStatus.FILLED,
            created_at=t0 + timedelta(seconds=60),
            updated_at=t0 + timedelta(seconds=60),
        )
        await repo.record_fill_and_update_order(
            sell_order,
            FillEvent(
                kiwoom_ord_no="K-2",
                order_id="ord_sell_1",
                symbol="005930",
                side=OrderSide.SELL,
                exec_price=71_200,
                exec_qty=10,
                expected_price=71_343,
                slippage_bps=20.0,
                fee_krw=106.8,
                tax_krw=1281.6,
                timestamp=t0 + timedelta(seconds=60),
            ),
        )

        # 3. Open & close winning position (condition:TAPE_EARLY_BREAK) and losing position (fallback)
        pos1 = Position(
            symbol="005930",
            quantity=10,
            entry_avg_price=70_070.0,
            take_profit_pct=1.5,
            stop_loss_pct=0.8,
            high_water_mark=71_500.0,
            detection_source="condition:TAPE_EARLY_BREAK",
            opened_at=t0 + timedelta(seconds=1),
        )
        pos1.position_id = await repo.open_position(pos1)
        await repo.update_position_highest(pos1.position_id, 71_600.0)
        pos1.high_water_mark = 71_600.0
        pos1.exit_price = 71_200.0
        pos1.exit_reason = CloseReason.TRAILING_STOP
        pos1.realized_pnl_krw = 9_806.49
        pos1.realized_pnl_pct = 1.40
        pos1.state = PositionState.CLOSED
        pos1.closed_at = t0 + timedelta(seconds=60)
        await repo.close_position(pos1)

        pos2 = Position(
            symbol="000660",
            quantity=5,
            entry_avg_price=180_000.0,
            take_profit_pct=1.5,
            stop_loss_pct=0.8,
            high_water_mark=180_000.0,
            detection_source="fallback",
            exit_price=178_500.0,
            exit_reason=CloseReason.HARD_SL,
            realized_pnl_krw=-9_200.0,
            realized_pnl_pct=-1.02,
            state=PositionState.CLOSED,
            opened_at=t0 + timedelta(seconds=120),
            closed_at=t0 + timedelta(seconds=180),
        )
        await repo.close_position(pos2)

        # 4. Verify daily summary statistics & detection_source breakdown
        summary = await repo.get_daily_summary(trade_date="2026-12-23")
        assert summary.trade_count == 2
        assert summary.win_count == 1
        assert summary.loss_count == 1
        assert summary.win_rate_pct == pytest.approx(50.0)
        assert summary.total_realized_pnl_krw == pytest.approx(606.49)
        assert summary.avg_slippage_bps == pytest.approx(15.0)
        assert summary.avg_llm_latency_ms == pytest.approx(1710.0)
        assert summary.decision_count == 2
        assert summary.fallback_count == 1

        assert summary.pnl_by_source["condition:TAPE_EARLY_BREAK"].realized_pnl_krw == pytest.approx(9_806.49)
        assert summary.pnl_by_source["condition:TAPE_EARLY_BREAK"].win_rate_pct == pytest.approx(100.0)
        assert summary.pnl_by_source["fallback"].realized_pnl_krw == pytest.approx(-9_200.0)
        assert summary.pnl_by_source["fallback"].win_rate_pct == pytest.approx(0.0)

        # 5. Export daily CSV journal (`exports/journal_20261223.csv`) and verify contents
        csv_path = await export_daily_journal_csv(
            repo,
            trade_date="2026-12-23",
            output_dir=tmp_path / "exports",
        )
        assert csv_path.name == "journal_20261223.csv"
        assert csv_path.exists()

        with csv_path.open("r", encoding="utf-8-sig", newline="") as fp:
            reader = csv.DictReader(fp)
            assert tuple(reader.fieldnames or ()) == JOURNAL_CSV_COLUMNS
            rows = list(reader)

        assert len(rows) == 2
        assert rows[0]["symbol"] == "005930"
        assert rows[0]["detection_source"] == "condition:TAPE_EARLY_BREAK"
        assert rows[0]["exit_reason"] == "TRAILING_STOP"
        assert rows[0]["entry_reason"] == "매도벽 시장가 소화 및 돌파 가속"
        assert float(rows[0]["avg_slippage_bps"]) == pytest.approx(15.0)
        assert rows[1]["symbol"] == "000660"
        assert rows[1]["exit_reason"] == "HARD_SL"
