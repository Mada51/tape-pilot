"""Read-only raw SQLite analytics & position LLM timeline queries for the web dashboard."""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from datetime import UTC, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any

_KST = timezone(timedelta(hours=9))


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


def _fmt_kst(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone(_KST).strftime("%Y-%m-%d %H:%M:%S")


def _fmt_kst_time(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone(_KST).strftime("%H:%M:%S")


def _safe_json_loads(raw: Any) -> dict[str, Any]:
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except ValueError:
        return {}


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row is not None


def _classify_detection_source(source: str | None) -> str:
    src = (source or "").strip().lower()
    if src.startswith("condition:"):
        return "condition"
    if src.startswith("ranking"):
        return "ranking"
    if src == "fallback" or src.startswith("fallback:"):
        return "fallback"
    return "other"


def _compute_gross_pnl_krw(entry_price: float, exit_price: float | None, qty: int) -> float:
    if exit_price is None or qty <= 0:
        return 0.0
    return round((float(exit_price) - float(entry_price)) * int(qty), 2)


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    if count == 0:
        return {
            "trade_count": 0,
            "win_count": 0,
            "loss_count": 0,
            "win_rate_pct": 0.0,
            "gross_pnl_krw": 0.0,
            "net_pnl_krw": 0.0,
            "total_cost_krw": 0.0,
            "avg_hold_seconds": 0.0,
        }
    wins = sum(1 for r in rows if r["net_pnl_krw"] > 0.0)
    losses = count - wins
    gross = round(sum(r["gross_pnl_krw"] for r in rows), 2)
    net = round(sum(r["net_pnl_krw"] for r in rows), 2)
    avg_hold = round(sum(r["hold_seconds"] for r in rows) / count, 1)
    return {
        "trade_count": count,
        "win_count": wins,
        "loss_count": losses,
        "win_rate_pct": round((wins / count) * 100.0, 2),
        "gross_pnl_krw": gross,
        "net_pnl_krw": net,
        "total_cost_krw": round(gross - net, 2),
        "avg_hold_seconds": avg_hold,
    }


def _empty_analytics(days: int, window_start_kst: str | None) -> dict[str, Any]:
    return {
        "days": days,
        "window_start_kst": window_start_kst,
        "summary": {
            "total_trades": 0,
            "win_count": 0,
            "loss_count": 0,
            "win_rate_pct": 0.0,
            "gross_pnl_krw": 0.0,
            "net_pnl_krw": 0.0,
            "total_cost_krw": 0.0,
            "avg_hold_seconds": 0.0,
        },
        "by_source_group": [],
        "by_detection_source": [],
        "by_exit_reason": [],
        "recent_positions": [],
        "top_blocked_signals": [],
    }


def query_analytics(
    db_path: Path | str | None,
    *,
    days: int = 7,
    recent_limit: int = 50,
    now_kst: datetime | None = None,
) -> dict[str, Any]:
    """Query positions & blocked_signals using raw sqlite3 without ORM or creating missing DBs."""
    ref_kst = (now_kst or datetime.now(_KST)).astimezone(_KST)
    cutoff_utc: datetime | None = None
    window_start_kst_str: str | None = None
    if days > 0:
        start_date = (ref_kst - timedelta(days=days - 1)).date()
        start_dt_kst = datetime.combine(start_date, time(0, 0), tzinfo=_KST)
        cutoff_utc = start_dt_kst.astimezone(UTC)
        window_start_kst_str = _fmt_kst(start_dt_kst)

    if db_path is None:
        return _empty_analytics(days, window_start_kst_str)
    db_str = str(db_path)
    if not db_str or db_str == ":memory:":
        return _empty_analytics(days, window_start_kst_str)
    path = Path(db_str)
    if not path.exists() or not path.is_file():
        return _empty_analytics(days, window_start_kst_str)

    conn = sqlite3.connect(str(path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        has_positions = _table_exists(conn, "positions")
        has_blocked = _table_exists(conn, "blocked_signals")

        closed_rows: list[dict[str, Any]] = []
        if has_positions:
            raw_positions = conn.execute(
                """
                SELECT id, symbol, detection_source, entry_price, qty, highest_price,
                       tp_pct, sl_pct, exit_price, exit_reason, realized_pnl_krw,
                       realized_pnl_pct, status, opened_at, closed_at
                FROM positions
                WHERE UPPER(status) = 'CLOSED' OR closed_at IS NOT NULL
                ORDER BY COALESCE(closed_at, opened_at) DESC, id DESC
                """
            ).fetchall()
            for r in raw_positions:
                opened_dt = _parse_iso_dt(r["opened_at"])
                closed_dt = _parse_iso_dt(r["closed_at"])
                ref_dt = closed_dt or opened_dt
                if cutoff_utc is not None and (ref_dt is None or ref_dt.astimezone(UTC) < cutoff_utc):
                    continue
                entry_px = float(r["entry_price"] or 0.0)
                exit_px = float(r["exit_price"]) if r["exit_price"] is not None else None
                qty = int(r["qty"] or 0)
                gross = _compute_gross_pnl_krw(entry_px, exit_px, qty)
                net = round(float(r["realized_pnl_krw"] or 0.0), 2)
                hold_sec = (
                    max(0.0, (closed_dt - opened_dt).total_seconds())
                    if (opened_dt is not None and closed_dt is not None)
                    else 0.0
                )
                src = str(r["detection_source"] or "unknown")
                closed_rows.append(
                    {
                        "id": int(r["id"]),
                        "symbol": str(r["symbol"]),
                        "detection_source": src,
                        "source_category": _classify_detection_source(src),
                        "entry_price": entry_px,
                        "exit_price": exit_px,
                        "qty": qty,
                        "highest_price": float(r["highest_price"] or 0.0),
                        "tp_pct": float(r["tp_pct"] or 0.0),
                        "sl_pct": float(r["sl_pct"] or 0.0),
                        "exit_reason": str(r["exit_reason"] or "UNKNOWN"),
                        "gross_pnl_krw": gross,
                        "net_pnl_krw": net,
                        "realized_pnl_krw": net,
                        "realized_pnl_pct": round(float(r["realized_pnl_pct"] or 0.0), 3),
                        "status": str(r["status"] or "CLOSED"),
                        "opened_at": r["opened_at"],
                        "closed_at": r["closed_at"],
                        "opened_at_kst": _fmt_kst(opened_dt),
                        "closed_at_kst": _fmt_kst(closed_dt),
                        "hold_seconds": round(hold_sec, 1),
                    }
                )

        # Group aggregations
        by_group_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_source_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_exit_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in closed_rows:
            by_group_map[row["source_category"]].append(row)
            by_source_map[row["detection_source"]].append(row)
            by_exit_map[row["exit_reason"]].append(row)

        summary_stats = _aggregate_rows(closed_rows)
        summary = {
            "total_trades": summary_stats["trade_count"],
            "win_count": summary_stats["win_count"],
            "loss_count": summary_stats["loss_count"],
            "win_rate_pct": summary_stats["win_rate_pct"],
            "gross_pnl_krw": summary_stats["gross_pnl_krw"],
            "net_pnl_krw": summary_stats["net_pnl_krw"],
            "total_cost_krw": summary_stats["total_cost_krw"],
            "avg_hold_seconds": summary_stats["avg_hold_seconds"],
        }

        group_labels = {
            "condition": "조건식 (condition)",
            "ranking": "랭킹 (ranking)",
            "fallback": "폴백 (fallback)",
            "other": "기타 (other)",
        }
        by_source_group = [
            {
                "source_category": grp,
                "label": group_labels[grp],
                **_aggregate_rows(by_group_map[grp]),
            }
            for grp in ("condition", "ranking", "fallback", "other")
            if grp in by_group_map
        ]

        by_detection_source = sorted(
            [
                {
                    "detection_source": src,
                    "source_category": _classify_detection_source(src),
                    **_aggregate_rows(items),
                }
                for src, items in by_source_map.items()
            ],
            key=lambda x: (-x["trade_count"], -x["net_pnl_krw"], x["detection_source"]),
        )

        by_exit_reason = sorted(
            [
                {
                    "exit_reason": reason,
                    **_aggregate_rows(items),
                }
                for reason, items in by_exit_map.items()
            ],
            key=lambda x: (-x["trade_count"], x["net_pnl_krw"], x["exit_reason"]),
        )

        # Blocked signals Top 10
        top_blocked: list[dict[str, Any]] = []
        if has_blocked:
            blocked_raw = conn.execute(
                """
                SELECT created_at, symbol, block_key, block_reason,
                       vwap_gap_pct, buy_ratio_10s, exec_strength_10s
                FROM blocked_signals
                ORDER BY created_at DESC, id DESC
                """
            ).fetchall()
            buckets: dict[str, dict[str, Any]] = {}
            for b in blocked_raw:
                dt = _parse_iso_dt(b["created_at"])
                if cutoff_utc is not None and (dt is None or dt.astimezone(UTC) < cutoff_utc):
                    continue
                key = str(b["block_key"] or "unknown")
                entry = buckets.get(key)
                if entry is None:
                    entry = {
                        "block_key": key,
                        "count": 0,
                        "symbols": set(),
                        "vwap_vals": [],
                        "buy_vals": [],
                        "str_vals": [],
                        "last_dt": dt,
                        "sample_reason": str(b["block_reason"] or ""),
                    }
                    buckets[key] = entry
                entry["count"] += 1
                if b["symbol"]:
                    entry["symbols"].add(str(b["symbol"]))
                if b["vwap_gap_pct"] is not None:
                    entry["vwap_vals"].append(float(b["vwap_gap_pct"]))
                if b["buy_ratio_10s"] is not None:
                    entry["buy_vals"].append(float(b["buy_ratio_10s"]))
                if b["exec_strength_10s"] is not None:
                    entry["str_vals"].append(float(b["exec_strength_10s"]))
                if dt is not None and (entry["last_dt"] is None or dt > entry["last_dt"]):
                    entry["last_dt"] = dt

            ranked = sorted(buckets.values(), key=lambda x: (-x["count"], x["block_key"]))[:10]
            for entry in ranked:
                top_blocked.append(
                    {
                        "block_key": entry["block_key"],
                        "count": entry["count"],
                        "symbol_count": len(entry["symbols"]),
                        "avg_vwap_gap_pct": (
                            round(sum(entry["vwap_vals"]) / len(entry["vwap_vals"]), 2)
                            if entry["vwap_vals"]
                            else None
                        ),
                        "avg_buy_ratio_10s": (
                            round(sum(entry["buy_vals"]) / len(entry["buy_vals"]), 3)
                            if entry["buy_vals"]
                            else None
                        ),
                        "avg_exec_strength_10s": (
                            round(sum(entry["str_vals"]) / len(entry["str_vals"]), 1)
                            if entry["str_vals"]
                            else None
                        ),
                        "last_seen_at_kst": _fmt_kst(entry["last_dt"]),
                        "sample_reason": entry["sample_reason"],
                    }
                )
    finally:
        conn.close()

    return {
        "days": days,
        "window_start_kst": window_start_kst_str,
        "summary": summary,
        "by_source_group": by_source_group,
        "by_detection_source": by_detection_source,
        "by_exit_reason": by_exit_reason,
        "recent_positions": closed_rows[: max(1, int(recent_limit))],
        "top_blocked_signals": top_blocked,
    }


def _extract_snapshot_metrics(snap: dict[str, Any]) -> dict[str, Any]:
    px_obj = snap.get("px") if isinstance(snap.get("px"), dict) else {}
    price_obj = snap.get("price") if isinstance(snap.get("price"), dict) else {}
    flow_obj = snap.get("flow") if isinstance(snap.get("flow"), dict) else {}
    ob_obj = snap.get("ob") if isinstance(snap.get("ob"), dict) else {}

    def _pick(*candidates: Any) -> Any:
        for val in candidates:
            if val is not None:
                return val
        return None

    return {
        "last_price": _pick(px_obj.get("last"), price_obj.get("last"), snap.get("last_price")),
        "vwap_gap_pct": _pick(
            px_obj.get("vwap_gap_pct"),
            price_obj.get("vwap_dev_pct"),
            snap.get("vwap_gap_pct"),
        ),
        "buy_ratio_10s": _pick(flow_obj.get("buy_ratio_10s"), snap.get("buy_ratio_10s")),
        "str_10s": _pick(flow_obj.get("str_10s"), snap.get("str_10s")),
        "bid_ask_ratio_5": _pick(
            ob_obj.get("bid_ask_ratio_5"),
            ob_obj.get("bid_ask_ratio"),
            snap.get("bid_ask_ratio_5"),
        ),
        "spread_ticks": _pick(ob_obj.get("spread_ticks"), snap.get("spread_ticks")),
    }


def query_position_timeline(
    db_path: Path | str | None,
    position_id: int,
) -> dict[str, Any] | None:
    """Return a single position plus chronological LLM decisions (`opened_at - 60s` ~ `closed_at + 30s`)."""
    if db_path is None:
        return None
    db_str = str(db_path)
    if not db_str or db_str == ":memory:":
        return None
    path = Path(db_str)
    if not path.exists() or not path.is_file():
        return None

    conn = sqlite3.connect(str(path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        if not _table_exists(conn, "positions"):
            return None
        row = conn.execute("SELECT * FROM positions WHERE id = ?", (int(position_id),)).fetchone()
        if row is None:
            return None

        symbol = str(row["symbol"])
        opened_dt = _parse_iso_dt(row["opened_at"])
        closed_dt = _parse_iso_dt(row["closed_at"])
        if opened_dt is None:
            return None
        ref_end_dt = closed_dt or datetime.now(UTC)
        win_start = opened_dt.astimezone(UTC) - timedelta(seconds=60)
        win_end = ref_end_dt.astimezone(UTC) + timedelta(seconds=30)

        entry_px = float(row["entry_price"] or 0.0)
        exit_px = float(row["exit_price"]) if row["exit_price"] is not None else None
        qty = int(row["qty"] or 0)
        gross = _compute_gross_pnl_krw(entry_px, exit_px, qty)
        net = round(float(row["realized_pnl_krw"] or 0.0), 2) if row["realized_pnl_krw"] is not None else None
        hold_sec = (
            max(0.0, (closed_dt - opened_dt).total_seconds())
            if closed_dt is not None
            else max(0.0, (datetime.now(UTC) - opened_dt).total_seconds())
        )

        position_info = {
            "id": int(row["id"]),
            "symbol": symbol,
            "detection_source": str(row["detection_source"] or "unknown"),
            "source_category": _classify_detection_source(str(row["detection_source"] or "")),
            "entry_price": entry_px,
            "exit_price": exit_px,
            "qty": qty,
            "highest_price": float(row["highest_price"] or 0.0),
            "tp_pct": float(row["tp_pct"] or 0.0),
            "sl_pct": float(row["sl_pct"] or 0.0),
            "exit_reason": row["exit_reason"],
            "gross_pnl_krw": gross,
            "realized_pnl_krw": net,
            "realized_pnl_pct": (
                round(float(row["realized_pnl_pct"]), 3) if row["realized_pnl_pct"] is not None else None
            ),
            "status": str(row["status"] or "OPEN"),
            "opened_at": row["opened_at"],
            "closed_at": row["closed_at"],
            "opened_at_kst": _fmt_kst(opened_dt),
            "closed_at_kst": _fmt_kst(closed_dt),
            "hold_seconds": round(hold_sec, 1),
        }

        decisions: list[dict[str, Any]] = []
        if _table_exists(conn, "llm_decisions"):
            raw_decs = conn.execute(
                """
                SELECT * FROM llm_decisions
                WHERE symbol = ?
                ORDER BY created_at ASC, id ASC
                """,
                (symbol,),
            ).fetchall()
            opened_utc = opened_dt.astimezone(UTC)
            closed_utc = closed_dt.astimezone(UTC) if closed_dt is not None else None
            for dec in raw_decs:
                dt = _parse_iso_dt(dec["created_at"])
                if dt is None:
                    continue
                dt_utc = dt.astimezone(UTC)
                if dt_utc < win_start or dt_utc > win_end:
                    continue
                if dt_utc < opened_utc:
                    phase = "BEFORE_ENTRY"
                elif closed_utc is not None and dt_utc > closed_utc:
                    phase = "AFTER_EXIT"
                else:
                    phase = "DURING_HOLD"

                dec_dict = dict(dec)
                snap = _safe_json_loads(dec_dict.get("input_snapshot_json"))
                metrics = _extract_snapshot_metrics(snap)
                ctx_raw = dec_dict.get("context_json")
                decisions.append(
                    {
                        "id": int(dec["id"]),
                        "created_at": dec["created_at"],
                        "created_at_kst": _fmt_kst(dt),
                        "time_kst": _fmt_kst_time(dt),
                        "phase": phase,
                        "trigger_type": str(dec["trigger_type"] or ""),
                        "action": str(dec["action"] or "HOLD"),
                        "confidence": round(float(dec["confidence"] or 0.0), 3),
                        "reason": str(dec["reason"] or ""),
                        "latency_ms": round(float(dec["latency_ms"] or 0.0), 1),
                        "is_fallback": bool(dec["is_fallback"]),
                        "risk_approved": bool(dec["risk_approved"]),
                        "risk_reject_reason": dec["risk_reject_reason"],
                        "snapshot_metrics": metrics,
                        "context": _safe_json_loads(ctx_raw),
                    }
                )

        fills: list[dict[str, Any]] = []
        if _table_exists(conn, "fills"):
            raw_fills = conn.execute(
                """
                SELECT id, order_id, side, fill_price, fill_qty, expected_price,
                       slippage_bps, fee_krw, tax_krw, filled_at
                FROM fills
                WHERE symbol = ?
                ORDER BY filled_at ASC, id ASC
                """,
                (symbol,),
            ).fetchall()
            for f in raw_fills:
                dt = _parse_iso_dt(f["filled_at"])
                if dt is None:
                    continue
                dt_utc = dt.astimezone(UTC)
                if dt_utc < win_start or dt_utc > win_end:
                    continue
                fills.append(
                    {
                        "id": int(f["id"]),
                        "order_id": str(f["order_id"]),
                        "side": str(f["side"]),
                        "fill_price": int(f["fill_price"]),
                        "fill_qty": int(f["fill_qty"]),
                        "expected_price": int(f["expected_price"]),
                        "slippage_bps": round(float(f["slippage_bps"] or 0.0), 2),
                        "fee_krw": round(float(f["fee_krw"] or 0.0), 2),
                        "tax_krw": round(float(f["tax_krw"] or 0.0), 2),
                        "filled_at_kst": _fmt_kst(dt),
                        "time_kst": _fmt_kst_time(dt),
                    }
                )
    finally:
        conn.close()

    return {
        "position": position_info,
        "window": {
            "start_kst": _fmt_kst(win_start),
            "end_kst": _fmt_kst(win_end),
        },
        "decisions": decisions,
        "fills": fills,
    }
