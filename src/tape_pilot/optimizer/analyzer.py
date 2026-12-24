"""EOD SQLite trade & telemetry analyzer (positions, llm_decisions, blocked_signals).

Generates a structured quantitative DiagnosticReport covering:
- Trade count, win rate, gross vs net P&L (pre/post round-trip costs), avg hold time, MDD
- Breakdowns by exit_reason, trigger_type, and detection_source
- Context breakdowns (from llm_decisions.context_json) by market_regime, is_3m_uptrend,
  and program_delta_5m_krw buckets
- Top loss patterns and top Stage-1 blocked_signals summary
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

_KST = timezone(timedelta(hours=9))
_ONE_EOK_KRW = 100_000_000


class BreakdownStats(BaseModel):
    """Aggregated performance stats for a single categorical slice."""

    trade_count: int = 0
    win_count: int = 0
    loss_count: int = 0
    win_rate_pct: float = 0.0
    gross_pnl_krw: float = 0.0
    net_pnl_krw: float = 0.0
    avg_hold_seconds: float = 0.0


class LossPatternSummary(BaseModel):
    """Summary of a recurring losing trade pattern."""

    exit_reason: str
    trigger_type: str
    market_regime: str
    trend_3m: str
    trade_count: int
    total_net_pnl_krw: float
    total_gross_pnl_krw: float
    avg_hold_seconds: float
    sample_symbols: list[str] = Field(default_factory=list)
    sample_reasons: list[str] = Field(default_factory=list)


class BlockedSignalSummary(BaseModel):
    """Summary of a Stage-1 blocked entry signal bucket."""

    block_key: str
    count: int
    avg_vwap_gap_pct: float | None = None
    avg_buy_ratio_10s: float | None = None
    avg_exec_strength_10s: float | None = None
    regime_counts: dict[str, int] = Field(default_factory=dict)
    sample_reason: str = ""


class DiagnosticReport(BaseModel):
    """Complete quantitative EOD diagnostic report from SQLite trade & telemetry logs."""

    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    db_path: str = ""
    lookback_days: int | None = None
    trading_dates: list[str] = Field(default_factory=list)
    initial_equity_krw: int = 10_000_000

    # Core trade metrics
    total_trades: int = 0
    win_count: int = 0
    loss_count: int = 0
    win_rate_pct: float = 0.0
    gross_pnl_krw: float = 0.0
    net_pnl_krw: float = 0.0
    total_cost_krw: float = 0.0
    gross_positive_net_negative_count: int = 0
    avg_hold_seconds: float = 0.0
    profit_factor: float | None = None
    max_drawdown_pct: float = 0.0
    max_drawdown_krw: float = 0.0

    # Decision overview
    total_decisions: int = 0
    approved_decisions: int = 0
    action_counts: dict[str, int] = Field(default_factory=dict)
    avg_llm_latency_ms: float = 0.0
    fallback_count: int = 0

    # Dimensional breakdowns
    by_exit_reason: dict[str, BreakdownStats] = Field(default_factory=dict)
    by_trigger_type: dict[str, BreakdownStats] = Field(default_factory=dict)
    by_detection_source: dict[str, BreakdownStats] = Field(default_factory=dict)
    by_market_regime: dict[str, BreakdownStats] = Field(default_factory=dict)
    by_3m_uptrend: dict[str, BreakdownStats] = Field(default_factory=dict)
    by_program_delta_5m: dict[str, BreakdownStats] = Field(default_factory=dict)

    # Diagnostic patterns
    top_loss_patterns: list[LossPatternSummary] = Field(default_factory=list)
    blocked_signals_total: int = 0
    top_blocked_signals: list[BlockedSignalSummary] = Field(default_factory=list)

    def to_prompt_dict(self) -> dict[str, Any]:
        """Serialize into a compact, JSON-friendly dict suitable for LLM reasoning prompts."""
        return self.model_dump(mode="json")


def _parse_iso_dt(raw: str | None) -> datetime | None:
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
    return dt


def _kst_date_str(raw: str | None) -> str | None:
    dt = _parse_iso_dt(raw)
    if dt is None:
        return None
    return dt.astimezone(_KST).strftime("%Y-%m-%d")


def _safe_json_loads(raw: Any) -> dict[str, Any]:
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except ValueError:
        return {}


def _bucket_program_delta_5m(delta_krw: Any) -> str:
    if delta_krw is None:
        return "UNKNOWN"
    try:
        val = float(delta_krw)
    except (TypeError, ValueError):
        return "UNKNOWN"
    if val <= -10 * _ONE_EOK_KRW:
        return "STRONG_SELL (<=-10억)"
    if val < 0:
        return "MILD_SELL (-10억~0)"
    if val < 10 * _ONE_EOK_KRW:
        return "MILD_BUY (0~+10억)"
    return "STRONG_BUY (>=+10억)"


def _extract_context_slices(context: dict[str, Any]) -> tuple[str, str, str]:
    """Return `(market_regime, trend_3m_label, program_delta_5m_bucket)` from context_json."""
    regime_obj = context.get("market_regime")
    regime = "UNKNOWN"
    if isinstance(regime_obj, dict) and regime_obj.get("regime"):
        regime = str(regime_obj["regime"]).upper()

    candles_obj = context.get("candles")
    trend_3m = "UNKNOWN"
    if isinstance(candles_obj, dict):
        is_up = candles_obj.get("is_3m_uptrend")
        if is_up is True:
            trend_3m = "UPTREND"
        elif is_up is False:
            trend_3m = "NOT_UPTREND"

    supply_obj = context.get("program_supply")
    prog_bucket = "UNKNOWN"
    if isinstance(supply_obj, dict):
        status = str(supply_obj.get("status") or "").upper()
        if status == "AVAILABLE" or supply_obj.get("program_delta_5m_krw") is not None:
            prog_bucket = _bucket_program_delta_5m(supply_obj.get("program_delta_5m_krw"))

    return regime, trend_3m, prog_bucket


def _aggregate_breakdown(rows: list[dict[str, Any]]) -> BreakdownStats:
    count = len(rows)
    if count == 0:
        return BreakdownStats()
    wins = sum(1 for r in rows if r["net_pnl_krw"] > 0.0)
    losses = count - wins
    gross = round(sum(r["gross_pnl_krw"] for r in rows), 2)
    net = round(sum(r["net_pnl_krw"] for r in rows), 2)
    avg_hold = round(sum(r["hold_seconds"] for r in rows) / count, 2)
    win_rate = round((wins / count) * 100.0, 2)
    return BreakdownStats(
        trade_count=count,
        win_count=wins,
        loss_count=losses,
        win_rate_pct=win_rate,
        gross_pnl_krw=gross,
        net_pnl_krw=net,
        avg_hold_seconds=avg_hold,
    )


def _compute_mdd(
    closed_trades: list[dict[str, Any]],
    *,
    initial_equity_krw: int,
) -> tuple[float, float]:
    """Compute `(max_drawdown_pct, max_drawdown_krw)` chronologically across closed trades."""
    if not closed_trades or initial_equity_krw <= 0:
        return 0.0, 0.0
    equity = float(initial_equity_krw)
    peak = equity
    max_dd_krw = 0.0
    max_dd_pct = 0.0

    for trade in closed_trades:
        equity += float(trade["net_pnl_krw"])
        if equity > peak:
            peak = equity
        dd_krw = max(0.0, peak - equity)
        dd_pct = (dd_krw / peak) * 100.0 if peak > 0 else 0.0
        if dd_krw > max_dd_krw:
            max_dd_krw = dd_krw
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

    return round(max_dd_pct, 4), round(max_dd_krw, 2)


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row is not None


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {str(r["name"]) for r in rows}


def analyze_database(
    db_path: Path | str,
    *,
    lookback_days: int | None = None,
    initial_equity_krw: int = 10_000_000,
) -> DiagnosticReport:
    """Analyze SQLite trading & telemetry tables and produce a quantitative DiagnosticReport."""
    path = Path(db_path)
    if not path.exists():
        return DiagnosticReport(
            db_path=str(path),
            lookback_days=lookback_days,
            initial_equity_krw=initial_equity_krw,
        )

    conn = sqlite3.connect(str(path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        has_positions = _table_exists(conn, "positions")
        has_decisions = _table_exists(conn, "llm_decisions")
        has_orders = _table_exists(conn, "orders")
        has_blocked = _table_exists(conn, "blocked_signals")

        positions_raw = (
            [dict(r) for r in conn.execute("SELECT * FROM positions ORDER BY opened_at ASC, id ASC").fetchall()]
            if has_positions
            else []
        )
        decisions_raw = (
            [dict(r) for r in conn.execute("SELECT * FROM llm_decisions ORDER BY created_at ASC, id ASC").fetchall()]
            if has_decisions
            else []
        )
        orders_raw = (
            [
                dict(r)
                for r in conn.execute(
                    "SELECT internal_order_id, decision_id, symbol, side, created_at FROM orders ORDER BY created_at ASC"
                ).fetchall()
            ]
            if has_orders
            else []
        )
        blocked_raw = (
            [dict(r) for r in conn.execute("SELECT * FROM blocked_signals ORDER BY created_at ASC, id ASC").fetchall()]
            if has_blocked
            else []
        )
    finally:
        conn.close()

    # Determine distinct KST trading dates across all tables for lookback_days filtering
    all_dates: set[str] = set()
    for p in positions_raw:
        d = _kst_date_str(p.get("closed_at") or p.get("opened_at"))
        if d:
            all_dates.add(d)
    for dec in decisions_raw:
        d = _kst_date_str(dec.get("created_at"))
        if d:
            all_dates.add(d)
    for b in blocked_raw:
        d = _kst_date_str(b.get("created_at"))
        if d:
            all_dates.add(d)

    sorted_dates = sorted(all_dates)
    if lookback_days is not None and lookback_days > 0:
        selected_dates = sorted_dates[-lookback_days:]
    else:
        selected_dates = sorted_dates
    selected_date_set = set(selected_dates)

    def _in_window(ts_raw: str | None) -> bool:
        if not selected_date_set:
            return True
        d = _kst_date_str(ts_raw)
        return d in selected_date_set if d is not None else False

    decisions_in_win = [d for d in decisions_raw if _in_window(d.get("created_at"))]
    blocked_in_win = [b for b in blocked_raw if _in_window(b.get("created_at"))]
    closed_positions = [
        p
        for p in positions_raw
        if (str(p.get("status") or "").upper() == "CLOSED" or p.get("closed_at") is not None)
        and _in_window(p.get("closed_at") or p.get("opened_at"))
    ]

    # Index decisions by id and by (symbol, timestamp) for accurate position->entry attribution
    decision_by_id: dict[int, dict[str, Any]] = {}
    buy_decisions_by_symbol: dict[str, list[tuple[datetime, dict[str, Any]]]] = defaultdict(list)
    for dec in decisions_raw:
        dec_id = dec.get("id")
        if dec_id is not None:
            decision_by_id[int(dec_id)] = dec
        if str(dec.get("action") or "").upper() == "BUY" and int(dec.get("risk_approved") or 0) == 1:
            dt = _parse_iso_dt(dec.get("created_at"))
            if dt is not None:
                buy_decisions_by_symbol[str(dec.get("symbol") or "")].append((dt, dec))

    buy_orders_by_symbol: dict[str, list[tuple[datetime, int]]] = defaultdict(list)
    for order in orders_raw:
        if str(order.get("side") or "").upper() == "BUY" and order.get("decision_id") is not None:
            dt = _parse_iso_dt(order.get("created_at"))
            if dt is not None:
                buy_orders_by_symbol[str(order.get("symbol") or "")].append(
                    (dt, int(order["decision_id"]))
                )

    def _find_entry_decision(symbol: str, opened_dt: datetime | None) -> dict[str, Any] | None:
        if opened_dt is None:
            return None
        # 1. Exact order link within [-180s, +15s] of position opened_at
        best_dec_id: int | None = None
        best_gap: float = 1e9
        for ord_dt, dec_id in buy_orders_by_symbol.get(symbol, ()):
            delta = (opened_dt - ord_dt).total_seconds()
            if -15.0 <= delta <= 180.0 and abs(delta) < best_gap:
                best_gap = abs(delta)
                best_dec_id = dec_id
        if best_dec_id is not None and best_dec_id in decision_by_id:
            return decision_by_id[best_dec_id]

        # 2. Fallback: nearest approved BUY decision for same symbol within [-180s, +15s]
        best_dec: dict[str, Any] | None = None
        best_gap = 1e9
        for dec_dt, dec in buy_decisions_by_symbol.get(symbol, ()):
            delta = (opened_dt - dec_dt).total_seconds()
            if -15.0 <= delta <= 180.0 and abs(delta) < best_gap:
                best_gap = abs(delta)
                best_dec = dec
        return best_dec

    enriched_trades: list[dict[str, Any]] = []
    for p in closed_positions:
        sym = str(p.get("symbol") or "")
        entry_px = float(p.get("entry_price") or 0.0)
        exit_px = float(p.get("exit_price") if p.get("exit_price") is not None else entry_px)
        qty = int(p.get("qty") or 0)
        gross_pnl = round((exit_px - entry_px) * qty, 2)
        net_pnl = round(
            float(p["realized_pnl_krw"]) if p.get("realized_pnl_krw") is not None else gross_pnl,
            2,
        )
        opened_dt = _parse_iso_dt(p.get("opened_at"))
        closed_dt = _parse_iso_dt(p.get("closed_at"))
        hold_sec = (
            max(0.0, (closed_dt - opened_dt).total_seconds())
            if opened_dt is not None and closed_dt is not None
            else 0.0
        )

        entry_dec = _find_entry_decision(sym, opened_dt)
        trigger_type = (
            str(entry_dec.get("trigger_type") or "UNKNOWN") if entry_dec is not None else "UNKNOWN"
        )
        context = _safe_json_loads(entry_dec.get("context_json")) if entry_dec is not None else {}
        regime, trend_3m, prog_bucket = _extract_context_slices(context)

        enriched_trades.append(
            {
                "symbol": sym,
                "exit_reason": str(p.get("exit_reason") or "UNKNOWN"),
                "detection_source": str(p.get("detection_source") or "unknown"),
                "trigger_type": trigger_type,
                "market_regime": regime,
                "trend_3m": trend_3m,
                "program_delta_5m": prog_bucket,
                "gross_pnl_krw": gross_pnl,
                "net_pnl_krw": net_pnl,
                "hold_seconds": hold_sec,
                "closed_at": closed_dt or opened_dt or datetime.min.replace(tzinfo=UTC),
                "entry_reason": str(entry_dec.get("reason") or "") if entry_dec is not None else "",
            }
        )

    enriched_trades.sort(key=lambda t: t["closed_at"])

    # Aggregate top-level trade metrics
    total_trades = len(enriched_trades)
    win_count = sum(1 for t in enriched_trades if t["net_pnl_krw"] > 0.0)
    loss_count = total_trades - win_count
    win_rate_pct = round((win_count / total_trades) * 100.0, 2) if total_trades > 0 else 0.0
    gross_pnl_krw = round(sum(t["gross_pnl_krw"] for t in enriched_trades), 2)
    net_pnl_krw = round(sum(t["net_pnl_krw"] for t in enriched_trades), 2)
    total_cost_krw = round(gross_pnl_krw - net_pnl_krw, 2)
    gross_pos_net_neg = sum(
        1 for t in enriched_trades if t["gross_pnl_krw"] > 0.0 and t["net_pnl_krw"] <= 0.0
    )
    avg_hold_seconds = (
        round(sum(t["hold_seconds"] for t in enriched_trades) / total_trades, 2)
        if total_trades > 0
        else 0.0
    )

    gross_wins = sum(t["net_pnl_krw"] for t in enriched_trades if t["net_pnl_krw"] > 0.0)
    gross_losses = abs(sum(t["net_pnl_krw"] for t in enriched_trades if t["net_pnl_krw"] < 0.0))
    profit_factor: float | None
    if gross_losses > 0.0:
        profit_factor = round(gross_wins / gross_losses, 3)
    elif gross_wins > 0.0:
        profit_factor = None
    else:
        profit_factor = 0.0 if total_trades > 0 else None

    mdd_pct, mdd_krw = _compute_mdd(enriched_trades, initial_equity_krw=initial_equity_krw)

    # Dimensional breakdowns
    def _group_by(field: str) -> dict[str, BreakdownStats]:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for t in enriched_trades:
            buckets[str(t[field])].append(t)
        return {k: _aggregate_breakdown(v) for k, v in sorted(buckets.items())}

    # Top loss patterns
    loss_groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for t in enriched_trades:
        if t["net_pnl_krw"] < 0.0:
            key = (t["exit_reason"], t["trigger_type"], t["market_regime"], t["trend_3m"])
            loss_groups[key].append(t)

    top_loss_patterns: list[LossPatternSummary] = []
    for (exit_r, trig_t, reg, tr3m), items in sorted(
        loss_groups.items(),
        key=lambda kv: sum(x["net_pnl_krw"] for x in kv[1]),
    )[:5]:
        top_loss_patterns.append(
            LossPatternSummary(
                exit_reason=exit_r,
                trigger_type=trig_t,
                market_regime=reg,
                trend_3m=tr3m,
                trade_count=len(items),
                total_net_pnl_krw=round(sum(x["net_pnl_krw"] for x in items), 2),
                total_gross_pnl_krw=round(sum(x["gross_pnl_krw"] for x in items), 2),
                avg_hold_seconds=round(sum(x["hold_seconds"] for x in items) / len(items), 2),
                sample_symbols=list(dict.fromkeys(x["symbol"] for x in items))[:5],
                sample_reasons=[r for r in dict.fromkeys(x["entry_reason"] for x in items) if r][:3],
            )
        )

    # Decision overview
    action_counter: Counter[str] = Counter()
    approved_decisions = 0
    fallback_count = 0
    latencies: list[float] = []
    for dec in decisions_in_win:
        action_counter[str(dec.get("action") or "HOLD").upper()] += 1
        if int(dec.get("risk_approved") or 0) == 1:
            approved_decisions += 1
        if int(dec.get("is_fallback") or 0) == 1:
            fallback_count += 1
        if dec.get("latency_ms") is not None:
            latencies.append(float(dec["latency_ms"]))

    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

    # Blocked signals summary
    blocked_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in blocked_in_win:
        blocked_groups[str(b.get("block_key") or "unknown")].append(b)

    top_blocked: list[BlockedSignalSummary] = []
    for block_key, items in sorted(blocked_groups.items(), key=lambda kv: -len(kv[1]))[:10]:
        vwaps = [float(x["vwap_gap_pct"]) for x in items if x.get("vwap_gap_pct") is not None]
        buys = [float(x["buy_ratio_10s"]) for x in items if x.get("buy_ratio_10s") is not None]
        strs = [
            float(x["exec_strength_10s"])
            for x in items
            if x.get("exec_strength_10s") is not None
        ]
        reg_counts: Counter[str] = Counter()
        for x in items:
            ctx = _safe_json_loads(x.get("context_json"))
            reg, _, _ = _extract_context_slices(ctx)
            reg_counts[reg] += 1
        top_blocked.append(
            BlockedSignalSummary(
                block_key=block_key,
                count=len(items),
                avg_vwap_gap_pct=round(sum(vwaps) / len(vwaps), 3) if vwaps else None,
                avg_buy_ratio_10s=round(sum(buys) / len(buys), 3) if buys else None,
                avg_exec_strength_10s=round(sum(strs) / len(strs), 2) if strs else None,
                regime_counts=dict(reg_counts),
                sample_reason=str(items[0].get("block_reason") or ""),
            )
        )

    return DiagnosticReport(
        db_path=str(path),
        lookback_days=lookback_days,
        trading_dates=selected_dates,
        initial_equity_krw=initial_equity_krw,
        total_trades=total_trades,
        win_count=win_count,
        loss_count=loss_count,
        win_rate_pct=win_rate_pct,
        gross_pnl_krw=gross_pnl_krw,
        net_pnl_krw=net_pnl_krw,
        total_cost_krw=total_cost_krw,
        gross_positive_net_negative_count=gross_pos_net_neg,
        avg_hold_seconds=avg_hold_seconds,
        profit_factor=profit_factor,
        max_drawdown_pct=mdd_pct,
        max_drawdown_krw=mdd_krw,
        total_decisions=len(decisions_in_win),
        approved_decisions=approved_decisions,
        action_counts=dict(action_counter),
        avg_llm_latency_ms=avg_latency,
        fallback_count=fallback_count,
        by_exit_reason=_group_by("exit_reason"),
        by_trigger_type=_group_by("trigger_type"),
        by_detection_source=_group_by("detection_source"),
        by_market_regime=_group_by("market_regime"),
        by_3m_uptrend=_group_by("trend_3m"),
        by_program_delta_5m=_group_by("program_delta_5m"),
        top_loss_patterns=top_loss_patterns,
        blocked_signals_total=len(blocked_in_win),
        top_blocked_signals=top_blocked,
    )
