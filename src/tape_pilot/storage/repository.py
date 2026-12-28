"""Raw SQL TradeRepository for llm_decisions, orders, fills, positions, and analytics."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta, timezone
from typing import Any

from pydantic import BaseModel, Field

from tape_pilot.llm_agent.client import LLMResult
from tape_pilot.models.order import FillEvent, OrderRecord, Position
from tape_pilot.models.symbol import normalize_symbol
from tape_pilot.storage.database import Database

_KST = timezone(timedelta(hours=9))


class SourcePnLSummary(BaseModel):
    """Per-detection_source trading performance breakdown."""

    detection_source: str
    trade_count: int = 0
    win_count: int = 0
    loss_count: int = 0
    win_rate_pct: float = 0.0
    realized_pnl_krw: float = 0.0


class DailySummary(BaseModel):
    """Aggregated daily performance, latency, slippage, and source PnL metrics."""

    trade_date: str | None = None
    trade_count: int = 0
    win_count: int = 0
    loss_count: int = 0
    win_rate_pct: float = 0.0
    total_realized_pnl_krw: float = 0.0
    avg_slippage_bps: float = 0.0
    avg_llm_latency_ms: float = 0.0
    decision_count: int = 0
    fallback_count: int = 0
    pnl_by_source: dict[str, SourcePnLSummary] = Field(default_factory=dict)


def _normalize_trade_date(trade_date: str | date | None) -> str | None:
    """Normalize a KST trade date (`date`, `YYYYMMDD`, or `YYYY-MM-DD`) to `YYYY-MM-DD`."""
    if trade_date is None:
        return None
    if isinstance(trade_date, date):
        return trade_date.strftime("%Y-%m-%d")
    cleaned = trade_date.strip()
    if not cleaned:
        return None
    if len(cleaned) == 8 and cleaned.isdigit():
        return f"{cleaned[:4]}-{cleaned[4:6]}-{cleaned[6:8]}"
    return date.fromisoformat(cleaned).strftime("%Y-%m-%d")


def _parse_iso_utc(raw: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string (supporting trailing `Z` and naive UTC) into UTC."""
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class TradeRepository:
    """Raw SQL repository executing all writes within explicit SQLite transactions."""

    def __init__(self, db: Database) -> None:
        self._db = db

    async def insert_decision(
        self,
        *,
        mode: str,
        symbol: str,
        detection_source: str,
        detected_elapsed_sec: float,
        trigger_type: str,
        input_snapshot: dict[str, Any] | str,
        llm_result: LLMResult,
        risk_approved: bool,
        risk_reject_reason: str | None = None,
        context_payload: dict[str, Any] | str | None = None,
        created_at: datetime | None = None,
    ) -> int:
        """Persist an LLM decision record with latency, token usage, multi-factor context, and risk outcome."""
        ts = (created_at or datetime.now(UTC)).isoformat()
        snapshot_json = (
            input_snapshot
            if isinstance(input_snapshot, str)
            else json.dumps(input_snapshot, ensure_ascii=False, separators=(",", ":"))
        )
        if context_payload is None:
            context_json: str | None = None
        elif isinstance(context_payload, str):
            context_json = context_payload
        else:
            context_json = json.dumps(context_payload, ensure_ascii=False, separators=(",", ":"))
        decision_json = llm_result.decision.model_dump_json()

        async with self._db.transaction() as tx:
            cursor = await tx.execute(
                """
                INSERT INTO llm_decisions (
                    created_at, mode, symbol, detection_source, detected_elapsed_sec,
                    trigger_type, input_snapshot_json, decision_json, action, confidence,
                    reason, provider, model, latency_ms, prompt_tokens, completion_tokens,
                    is_fallback, risk_approved, risk_reject_reason, context_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    mode,
                    normalize_symbol(symbol),
                    detection_source,
                    float(detected_elapsed_sec),
                    trigger_type,
                    snapshot_json,
                    decision_json,
                    llm_result.decision.action.value,
                    float(llm_result.decision.confidence),
                    llm_result.decision.reason,
                    llm_result.provider,
                    llm_result.model,
                    float(llm_result.latency_ms),
                    llm_result.usage.prompt_tokens,
                    llm_result.usage.completion_tokens,
                    1 if llm_result.is_fallback else 0,
                    1 if risk_approved else 0,
                    risk_reject_reason,
                    context_json,
                ),
            )
            assert cursor.lastrowid is not None
            return int(cursor.lastrowid)

    async def insert_blocked_signal(
        self,
        *,
        mode: str,
        symbol: str,
        detection_source: str,
        block_key: str,
        block_reason: str,
        last_price: int = 0,
        vwap_gap_pct: float | None = None,
        buy_ratio_10s: float | None = None,
        exec_strength_10s: float | None = None,
        context_payload: dict[str, Any] | str | None = None,
        created_at: datetime | None = None,
    ) -> int:
        """Persist a sampled Stage-1 blocked entry signal for post-market missed-opportunity analysis."""
        ts = (created_at or datetime.now(UTC)).isoformat()
        if context_payload is None:
            context_json: str | None = None
        elif isinstance(context_payload, str):
            context_json = context_payload
        else:
            context_json = json.dumps(context_payload, ensure_ascii=False, separators=(",", ":"))

        async with self._db.transaction() as tx:
            cursor = await tx.execute(
                """
                INSERT INTO blocked_signals (
                    created_at, mode, symbol, detection_source, block_key, block_reason,
                    last_price, vwap_gap_pct, buy_ratio_10s, exec_strength_10s, context_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    mode,
                    normalize_symbol(symbol),
                    detection_source,
                    block_key,
                    block_reason,
                    int(last_price),
                    float(vwap_gap_pct) if vwap_gap_pct is not None else None,
                    float(buy_ratio_10s) if buy_ratio_10s is not None else None,
                    float(exec_strength_10s) if exec_strength_10s is not None else None,
                    context_json,
                ),
            )
            assert cursor.lastrowid is not None
            return int(cursor.lastrowid)

    async def get_blocked_signals(
        self,
        *,
        trade_date: str | date | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Query sampled Stage-1 blocked entry signals for post-market AI analysis."""
        norm_date = _normalize_trade_date(trade_date)
        if norm_date is not None:
            cursor = await self._db.connection.execute(
                """
                SELECT id, created_at, mode, symbol, detection_source, block_key, block_reason,
                       last_price, vwap_gap_pct, buy_ratio_10s, exec_strength_10s, context_json
                FROM blocked_signals
                WHERE date(datetime(created_at, '+9 hours')) = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (norm_date, int(limit)),
            )
        else:
            cursor = await self._db.connection.execute(
                """
                SELECT id, created_at, mode, symbol, detection_source, block_key, block_reason,
                       last_price, vwap_gap_pct, buy_ratio_10s, exec_strength_10s, context_json
                FROM blocked_signals
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def upsert_order(self, order: OrderRecord) -> None:
        """Insert or update an order record inside an explicit transaction."""
        async with self._db.transaction() as tx:
            await self._upsert_order_in_tx(tx, order)

    @staticmethod
    async def _upsert_order_in_tx(tx: Any, order: OrderRecord) -> None:
        await tx.execute(
            """
            INSERT INTO orders (
                internal_order_id, broker_order_no, decision_id, symbol, side,
                order_type, qty, price, filled_qty, avg_fill_price, expected_price,
                status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(internal_order_id) DO UPDATE SET
                broker_order_no = excluded.broker_order_no,
                filled_qty = excluded.filled_qty,
                avg_fill_price = excluded.avg_fill_price,
                status = excluded.status,
                updated_at = excluded.updated_at
            """,
            (
                order.order_id,
                order.kiwoom_ord_no,
                order.decision_id,
                normalize_symbol(order.symbol),
                order.side.value,
                order.order_type.value,
                int(order.req_qty),
                int(order.req_price),
                int(order.filled_qty),
                float(order.avg_fill_price),
                int(order.expected_price),
                order.status.value,
                order.created_at.isoformat(),
                order.updated_at.isoformat(),
            ),
        )

    async def record_fill_and_update_order(
        self,
        order: OrderRecord,
        fill: FillEvent,
    ) -> int:
        """Atomically upsert `orders` and insert `fills` inside a single SQLite transaction."""
        async with self._db.transaction() as tx:
            await self._upsert_order_in_tx(tx, order)
            cursor = await tx.execute(
                """
                INSERT INTO fills (
                    order_id, symbol, side, fill_price, fill_qty, expected_price,
                    slippage_bps, fee_krw, tax_krw, filled_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order.order_id,
                    normalize_symbol(fill.symbol),
                    fill.side.value,
                    int(fill.exec_price),
                    int(fill.exec_qty),
                    int(fill.expected_price or order.expected_price or fill.exec_price),
                    float(fill.slippage_bps),
                    float(fill.fee_krw),
                    float(fill.tax_krw),
                    fill.timestamp.isoformat(),
                ),
            )
            assert cursor.lastrowid is not None
            return int(cursor.lastrowid)

    async def open_position(self, pos: Position) -> int:
        """Insert a newly opened position (or update existing active OPEN/CLOSING row for symbol)."""
        norm_sym = normalize_symbol(pos.symbol)
        async with self._db.transaction() as tx:
            existing_cur = await tx.execute(
                """
                SELECT id FROM positions
                WHERE symbol = ? AND status IN ('OPEN', 'CLOSING')
                ORDER BY id DESC
                LIMIT 1
                """,
                (norm_sym,),
            )
            existing_row = await existing_cur.fetchone()
            if existing_row is not None:
                existing_id = int(existing_row["id"])
                await tx.execute(
                    """
                    UPDATE positions
                    SET entry_price = ?, qty = ?, highest_price = ?
                    WHERE id = ?
                    """,
                    (
                        float(pos.entry_avg_price),
                        int(pos.quantity),
                        float(pos.highest_price),
                        existing_id,
                    ),
                )
                return existing_id

            cursor = await tx.execute(
                """
                INSERT INTO positions (
                    symbol, detection_source, entry_price, qty, highest_price,
                    tp_pct, sl_pct, status, opened_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    norm_sym,
                    pos.detection_source,
                    float(pos.entry_avg_price),
                    int(pos.quantity),
                    float(pos.highest_price),
                    float(pos.take_profit_pct),
                    float(pos.stop_loss_pct),
                    pos.state.value,
                    pos.opened_at.isoformat(),
                ),
            )
            assert cursor.lastrowid is not None
            return int(cursor.lastrowid)

    async def update_position_fill(self, pos: Position) -> None:
        """Persist updated quantity, average entry price, and highest price after a partial BUY fill."""
        if pos.position_id is None:
            return
        async with self._db.transaction() as tx:
            await tx.execute(
                """
                UPDATE positions
                SET entry_price = ?, qty = ?, highest_price = ?
                WHERE id = ?
                """,
                (
                    float(pos.entry_avg_price),
                    int(pos.quantity),
                    float(pos.highest_price),
                    int(pos.position_id),
                ),
            )

    async def update_position_highest(self, position_id: int, highest_price: float) -> None:
        """Persist updated intraday highest price for an open position."""
        async with self._db.transaction() as tx:
            await tx.execute(
                "UPDATE positions SET highest_price = ? WHERE id = ?",
                (float(highest_price), int(position_id)),
            )

    async def close_position(self, pos: Position) -> int:
        """Persist closed position metrics (updates existing row or inserts if untracked)."""
        closed_ts = (pos.closed_at or datetime.now(UTC)).isoformat()
        exit_reason = pos.exit_reason.value if pos.exit_reason else None

        async with self._db.transaction() as tx:
            if pos.position_id is not None:
                await tx.execute(
                    """
                    UPDATE positions
                    SET entry_price = ?, qty = ?, highest_price = ?,
                        exit_price = ?, exit_reason = ?, realized_pnl_krw = ?,
                        realized_pnl_pct = ?, status = 'CLOSED', closed_at = ?
                    WHERE id = ?
                    """,
                    (
                        float(pos.entry_avg_price),
                        int(pos.quantity),
                        float(pos.highest_price),
                        float(pos.exit_price) if pos.exit_price is not None else None,
                        exit_reason,
                        float(pos.realized_pnl_krw) if pos.realized_pnl_krw is not None else None,
                        float(pos.realized_pnl_pct) if pos.realized_pnl_pct is not None else None,
                        closed_ts,
                        int(pos.position_id),
                    ),
                )
                return int(pos.position_id)

            cursor = await tx.execute(
                """
                INSERT INTO positions (
                    symbol, detection_source, entry_price, qty, highest_price,
                    tp_pct, sl_pct, exit_price, exit_reason, realized_pnl_krw,
                    realized_pnl_pct, status, opened_at, closed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'CLOSED', ?, ?)
                """,
                (
                    normalize_symbol(pos.symbol),
                    pos.detection_source,
                    float(pos.entry_avg_price),
                    int(pos.quantity),
                    float(pos.highest_price),
                    float(pos.take_profit_pct),
                    float(pos.stop_loss_pct),
                    float(pos.exit_price) if pos.exit_price is not None else None,
                    exit_reason,
                    float(pos.realized_pnl_krw) if pos.realized_pnl_krw is not None else None,
                    float(pos.realized_pnl_pct) if pos.realized_pnl_pct is not None else None,
                    pos.opened_at.isoformat(),
                    closed_ts,
                ),
            )
            assert cursor.lastrowid is not None
            return int(cursor.lastrowid)

    async def get_recent_decisions(self, *, limit: int = 50) -> list[dict[str, Any]]:
        """Fetch latest LLM decisions for CLI reports or Phase 6 real-time dashboard."""
        cursor = await self._db.connection.execute(
            """
            SELECT id, created_at, mode, symbol, detection_source, detected_elapsed_sec,
                   trigger_type, action, confidence, reason, provider, model, latency_ms,
                   prompt_tokens, completion_tokens, is_fallback, risk_approved,
                   risk_reject_reason, context_json
            FROM llm_decisions
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def count_daily_entries(self, *, trade_date: str | date) -> int:
        """Count positions opened on the given KST (`+9 hours`) trade date."""
        norm_date = _normalize_trade_date(trade_date)
        if norm_date is None:
            return 0
        cursor = await self._db.connection.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM positions
            WHERE date(datetime(opened_at, '+9 hours')) = ?
            """,
            (norm_date,),
        )
        row = await cursor.fetchone()
        return int(row["cnt"] or 0) if row is not None else 0

    async def get_daily_symbol_exit_stats(
        self,
        *,
        trade_date: str | date,
    ) -> dict[str, tuple[int, datetime | None]]:
        """Return `{symbol: (exit_count, last_closed_utc)}` for KST trade date restarts."""
        norm_date = _normalize_trade_date(trade_date)
        if norm_date is None:
            return {}
        cursor = await self._db.connection.execute(
            """
            SELECT symbol,
                   COUNT(*) AS exit_cnt,
                   MAX(COALESCE(closed_at, opened_at)) AS last_closed
            FROM positions
            WHERE status = 'CLOSED'
              AND date(datetime(COALESCE(closed_at, opened_at), '+9 hours')) = ?
            GROUP BY symbol
            """,
            (norm_date,),
        )
        rows = await cursor.fetchall()
        stats: dict[str, tuple[int, datetime | None]] = {}
        for row in rows:
            sym = normalize_symbol(str(row["symbol"] or ""))
            if not sym:
                continue
            exit_cnt = int(row["exit_cnt"] or 0)
            last_closed = _parse_iso_utc(row["last_closed"])
            stats[sym] = (exit_cnt, last_closed)
        return stats

    async def get_daily_summary(self, *, trade_date: str | date | None = None) -> DailySummary:
        """Compute trade count, win rate, avg slippage, avg LLM latency, and PnL by detection_source.

        When `trade_date` is supplied, timestamps are converted to KST (`+9 hours`) before matching.
        """
        norm_date = _normalize_trade_date(trade_date)
        conn = self._db.connection

        # 1. Closed positions summary & per-source PnL
        if norm_date is not None:
            pos_cur = await conn.execute(
                """
                SELECT detection_source,
                       COUNT(*) AS trade_cnt,
                       SUM(CASE WHEN COALESCE(realized_pnl_krw, 0) > 0 THEN 1 ELSE 0 END) AS wins,
                       SUM(CASE WHEN COALESCE(realized_pnl_krw, 0) <= 0 THEN 1 ELSE 0 END) AS losses,
                       COALESCE(SUM(realized_pnl_krw), 0.0) AS total_pnl
                FROM positions
                WHERE status = 'CLOSED'
                  AND date(datetime(COALESCE(closed_at, opened_at), '+9 hours')) = ?
                GROUP BY detection_source
                """,
                (norm_date,),
            )
        else:
            pos_cur = await conn.execute(
                """
                SELECT detection_source,
                       COUNT(*) AS trade_cnt,
                       SUM(CASE WHEN COALESCE(realized_pnl_krw, 0) > 0 THEN 1 ELSE 0 END) AS wins,
                       SUM(CASE WHEN COALESCE(realized_pnl_krw, 0) <= 0 THEN 1 ELSE 0 END) AS losses,
                       COALESCE(SUM(realized_pnl_krw), 0.0) AS total_pnl
                FROM positions
                WHERE status = 'CLOSED'
                GROUP BY detection_source
                """
            )
        pos_rows = await pos_cur.fetchall()

        total_trades = 0
        total_wins = 0
        total_losses = 0
        total_pnl = 0.0
        pnl_by_source: dict[str, SourcePnLSummary] = {}

        for row in pos_rows:
            src = str(row["detection_source"] or "unknown")
            cnt = int(row["trade_cnt"] or 0)
            wins = int(row["wins"] or 0)
            losses = int(row["losses"] or 0)
            pnl = float(row["total_pnl"] or 0.0)
            total_trades += cnt
            total_wins += wins
            total_losses += losses
            total_pnl += pnl
            pnl_by_source[src] = SourcePnLSummary(
                detection_source=src,
                trade_count=cnt,
                win_count=wins,
                loss_count=losses,
                win_rate_pct=round((wins / cnt) * 100.0, 2) if cnt > 0 else 0.0,
                realized_pnl_krw=round(pnl, 2),
            )

        # 2. Average execution slippage (bps)
        if norm_date is not None:
            fill_cur = await conn.execute(
                """
                SELECT COALESCE(AVG(slippage_bps), 0.0) AS avg_slip
                FROM fills
                WHERE date(datetime(filled_at, '+9 hours')) = ?
                """,
                (norm_date,),
            )
        else:
            fill_cur = await conn.execute(
                "SELECT COALESCE(AVG(slippage_bps), 0.0) AS avg_slip FROM fills"
            )
        fill_row = await fill_cur.fetchone()
        avg_slip = float(fill_row["avg_slip"] or 0.0) if fill_row else 0.0

        # 3. LLM latency & counts
        if norm_date is not None:
            dec_cur = await conn.execute(
                """
                SELECT COUNT(*) AS cnt,
                       COALESCE(SUM(is_fallback), 0) AS fb_cnt,
                       COALESCE(AVG(latency_ms), 0.0) AS avg_lat
                FROM llm_decisions
                WHERE date(datetime(created_at, '+9 hours')) = ?
                """,
                (norm_date,),
            )
        else:
            dec_cur = await conn.execute(
                """
                SELECT COUNT(*) AS cnt,
                       COALESCE(SUM(is_fallback), 0) AS fb_cnt,
                       COALESCE(AVG(latency_ms), 0.0) AS avg_lat
                FROM llm_decisions
                """
            )
        dec_row = await dec_cur.fetchone()
        dec_cnt = int(dec_row["cnt"] or 0) if dec_row else 0
        fb_cnt = int(dec_row["fb_cnt"] or 0) if dec_row else 0
        avg_lat = float(dec_row["avg_lat"] or 0.0) if dec_row else 0.0

        win_rate = round((total_wins / total_trades) * 100.0, 2) if total_trades > 0 else 0.0
        return DailySummary(
            trade_date=norm_date,
            trade_count=total_trades,
            win_count=total_wins,
            loss_count=total_losses,
            win_rate_pct=win_rate,
            total_realized_pnl_krw=round(total_pnl, 2),
            avg_slippage_bps=round(avg_slip, 2),
            avg_llm_latency_ms=round(avg_lat, 2),
            decision_count=dec_cnt,
            fallback_count=fb_cnt,
            pnl_by_source=pnl_by_source,
        )

    async def get_daily_journal_rows(
        self,
        *,
        trade_date: str | date | None = None,
    ) -> list[dict[str, Any]]:
        """Query closed position rows joined with fill slippage/costs and entry LLM reason."""
        norm_date = _normalize_trade_date(trade_date)
        date_clause = (
            "AND date(datetime(COALESCE(p.closed_at, p.opened_at), '+9 hours')) = ?"
            if norm_date is not None
            else ""
        )
        params: tuple[Any, ...] = (norm_date,) if norm_date is not None else ()
        cursor = await self._db.connection.execute(
            f"""
            SELECT
                p.id AS position_id,
                p.symbol,
                p.detection_source,
                p.entry_price,
                p.qty,
                p.highest_price,
                p.tp_pct,
                p.sl_pct,
                p.exit_price,
                p.exit_reason,
                p.realized_pnl_krw,
                p.realized_pnl_pct,
                p.opened_at,
                p.closed_at,
                COALESCE(
                    (
                        SELECT AVG(f.slippage_bps)
                        FROM fills f
                        WHERE f.symbol = p.symbol
                          AND f.filled_at >= p.opened_at
                          AND (p.closed_at IS NULL OR f.filled_at <= p.closed_at)
                    ),
                    0.0
                ) AS avg_slippage_bps,
                COALESCE(
                    (
                        SELECT SUM(f.fee_krw)
                        FROM fills f
                        WHERE f.symbol = p.symbol
                          AND f.filled_at >= p.opened_at
                          AND (p.closed_at IS NULL OR f.filled_at <= p.closed_at)
                    ),
                    0.0
                ) AS total_fee_krw,
                COALESCE(
                    (
                        SELECT SUM(f.tax_krw)
                        FROM fills f
                        WHERE f.symbol = p.symbol
                          AND f.filled_at >= p.opened_at
                          AND (p.closed_at IS NULL OR f.filled_at <= p.closed_at)
                    ),
                    0.0
                ) AS total_tax_krw,
                COALESCE(
                    (
                        SELECT d.reason
                        FROM llm_decisions d
                        WHERE d.symbol = p.symbol
                          AND d.action = 'BUY'
                          AND d.risk_approved = 1
                          AND d.created_at <= p.opened_at
                        ORDER BY d.id DESC
                        LIMIT 1
                    ),
                    ''
                ) AS entry_reason
            FROM positions p
            WHERE p.status = 'CLOSED'
              {date_clause}
            ORDER BY p.closed_at ASC, p.id ASC
            """,
            params,
        )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]
