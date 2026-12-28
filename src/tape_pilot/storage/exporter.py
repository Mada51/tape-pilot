"""Daily trading journal CSV exporter (`exports/journal_YYYYMMDD.csv`)."""

from __future__ import annotations

import csv
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from tape_pilot.storage.repository import TradeRepository

_KST = timezone(timedelta(hours=9))

JOURNAL_CSV_COLUMNS: tuple[str, ...] = (
    "position_id",
    "symbol",
    "detection_source",
    "entry_price",
    "qty",
    "highest_price",
    "tp_pct",
    "sl_pct",
    "exit_price",
    "exit_reason",
    "realized_pnl_krw",
    "realized_pnl_pct",
    "avg_slippage_bps",
    "total_fee_krw",
    "total_tax_krw",
    "entry_reason",
    "opened_at",
    "closed_at",
)


def _normalize_date_strings(trade_date: str | date | None) -> tuple[str, str]:
    """Return `(iso_yyyy_mm_dd, compact_yyyymmdd)` for query filtering & filename (KST default)."""
    if trade_date is None:
        today = datetime.now(_KST).date()
        return today.strftime("%Y-%m-%d"), today.strftime("%Y%m%d")
    if isinstance(trade_date, date):
        return trade_date.strftime("%Y-%m-%d"), trade_date.strftime("%Y%m%d")
    cleaned = trade_date.strip()
    if len(cleaned) == 8 and cleaned.isdigit():
        return f"{cleaned[:4]}-{cleaned[4:6]}-{cleaned[6:8]}", cleaned
    parsed = date.fromisoformat(cleaned)
    return parsed.strftime("%Y-%m-%d"), parsed.strftime("%Y%m%d")


async def export_daily_journal_csv(
    repo: TradeRepository,
    *,
    trade_date: str | date | None = None,
    output_dir: Path | str = Path("exports"),
) -> Path:
    """Export closed daily trade journal rows to `<output_dir>/journal_YYYYMMDD.csv`."""
    iso_date, yyyymmdd = _normalize_date_strings(trade_date)
    rows = await repo.get_daily_journal_rows(trade_date=iso_date)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"journal_{yyyymmdd}.csv"

    with out_path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=JOURNAL_CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            formatted = dict(row)
            formatted["avg_slippage_bps"] = round(float(row.get("avg_slippage_bps") or 0.0), 2)
            formatted["total_fee_krw"] = round(float(row.get("total_fee_krw") or 0.0), 2)
            formatted["total_tax_krw"] = round(float(row.get("total_tax_krw") or 0.0), 2)
            writer.writerow(formatted)

    return out_path
