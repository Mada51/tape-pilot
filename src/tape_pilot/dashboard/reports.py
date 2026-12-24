"""Safe EOD report discovery, JSON loader, path-traversal guard, and legacy Markdown fallback."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_KST = timezone(timedelta(hours=9))
REPORT_ID_RE = re.compile(r"^eod_(\d{8})_(\d{4})(?:_(\d{2}))?$")


def validate_report_id(report_id: str) -> str:
    """Strictly whitelist report IDs (`eod_YYYYMMDD_HHMM[_SS]`) to block path traversal attacks."""
    if not isinstance(report_id, str) or not REPORT_ID_RE.fullmatch(report_id):
        raise ValueError(f"Invalid report_id: {report_id!r}")
    return report_id


def _safe_resolve_under(report_dir: Path, filename: str) -> Path:
    base = report_dir.resolve()
    target = (base / filename).resolve()
    if target.parent != base:
        raise ValueError(f"Path escapes report directory: {filename!r}")
    return target


def _generated_at_from_id(report_id: str) -> str | None:
    m = REPORT_ID_RE.fullmatch(report_id)
    if not m:
        return None
    date_part, hhmm, ss = m.group(1), m.group(2), m.group(3) or "00"
    try:
        dt = datetime(
            int(date_part[0:4]),
            int(date_part[4:6]),
            int(date_part[6:8]),
            int(hhmm[0:2]),
            int(hhmm[2:4]),
            int(ss),
            tzinfo=_KST,
        )
        return dt.isoformat()
    except ValueError:
        return None


def _parse_float(raw: str | None) -> float | None:
    if not raw:
        return None
    cleaned = raw.replace(",", "").replace("+", "").replace("원", "").replace("%", "").replace("초", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def parse_legacy_markdown_report(report_id: str, md_text: str) -> dict[str, Any]:
    """Best-effort structured fallback for older `.md`-only EOD reports without sibling `.json`."""
    raw_verdict_m = re.search(
        r"\*\*최종 판정\*\*:\s*`?(CANDIDATE_SELECTED|ACCEPTED|NO_CHANGE)`?(?:\s*\(([^)]*)\))?",
        md_text,
    )
    raw_verdict = raw_verdict_m.group(1) if raw_verdict_m else "NO_CHANGE"
    verdict = "ACCEPTED" if raw_verdict in ("CANDIDATE_SELECTED", "ACCEPTED") else "NO_CHANGE"
    verdict_reason = (raw_verdict_m.group(2) or "").strip() if raw_verdict_m else ""

    model_m = re.search(r"\*\*제안 모델\*\*:\s*`([^`]+)`", md_text)
    proposer_model = model_m.group(1).strip() if model_m else "unknown"

    pr_url_m = re.search(r"https://github\.com/[^\s)]+/pull/\d+", md_text)
    pr_url = pr_url_m.group(0) if pr_url_m else None

    trades_m = re.search(r"\|\s*총 거래 수\s*\|\s*(\d+)건\s*\(승\s*(\d+)\s*/\s*패\s*(\d+)\)", md_text)
    win_rate_m = re.search(r"\|\s*승률\s*\|\s*([\d.]+)%", md_text)
    gross_m = re.search(r"\|\s*Gross 손익[^|]*\|\s*([+-]?[\d,]+(?:\.\d+)?)원", md_text)
    net_m = re.search(r"\|\s*Net 손익[^|]*\|\s*([+-]?[\d,]+(?:\.\d+)?)원", md_text)
    hold_m = re.search(r"\|\s*평균 보유시간\s*\|\s*([\d.]+)초", md_text)
    mdd_m = re.search(r"\|\s*최대낙폭 \(MDD\)\s*\|\s*([\d.]+)%\s*\(([\d,]+(?:\.\d+)?)원\)", md_text)
    blocked_m = re.search(r"\|\s*Stage-1 차단 시그널\s*\|\s*(\d+)건", md_text)

    diff_m = re.search(r"```diff\s*\n(.*?)```", md_text, re.DOTALL)
    winner_diff = diff_m.group(1) if diff_m else ""

    return {
        "schema_version": 0,
        "report_id": report_id,
        "is_legacy_markdown_fallback": True,
        "generated_at": _generated_at_from_id(report_id),
        "verdict": verdict,
        "raw_verdict": raw_verdict,
        "verdict_reason": verdict_reason,
        "winner_name": None,
        "proposer_model": proposer_model,
        "proposal_summary": "",
        "pr": {
            "created": pr_url is not None,
            "status": "legacy_markdown",
            "branch": None,
            "pr_url": pr_url,
            "method": None,
            "diff": winner_diff,
            "detail": "",
        },
        "kpi": {
            "trading_dates": [],
            "db_path": "",
            "total_trades": int(trades_m.group(1)) if trades_m else 0,
            "win_count": int(trades_m.group(2)) if trades_m else 0,
            "loss_count": int(trades_m.group(3)) if trades_m else 0,
            "win_rate_pct": _parse_float(win_rate_m.group(1)) if win_rate_m else 0.0,
            "gross_pnl_krw": _parse_float(gross_m.group(1)) if gross_m else 0.0,
            "net_pnl_krw": _parse_float(net_m.group(1)) if net_m else 0.0,
            "total_cost_krw": 0.0,
            "gross_positive_net_negative_count": 0,
            "avg_hold_seconds": _parse_float(hold_m.group(1)) if hold_m else 0.0,
            "profit_factor": None,
            "max_drawdown_pct": _parse_float(mdd_m.group(1)) if mdd_m else 0.0,
            "max_drawdown_krw": _parse_float(mdd_m.group(2)) if mdd_m else 0.0,
            "total_decisions": 0,
            "approved_decisions": 0,
            "fallback_count": 0,
            "avg_llm_latency_ms": 0.0,
            "blocked_signals_total": int(blocked_m.group(1)) if blocked_m else 0,
        },
        "breakdowns": {
            "exit_reason": {},
            "trigger_type": {},
            "detection_source": {},
            "market_regime": {},
            "is_3m_uptrend": {},
            "program_delta_5m_krw": {},
        },
        "top_loss_patterns": [],
        "top_blocked_signals": [],
        "split": None,
        "ab_comparison": None,
        "winner_diff": winner_diff,
    }


def _read_report_pair(report_dir: Path, report_id: str) -> tuple[dict[str, Any] | None, str, bool]:
    """Return `(structured_dict, markdown_text, has_json)` for a validated `report_id`."""
    json_path = _safe_resolve_under(report_dir, f"{report_id}.json")
    md_path = _safe_resolve_under(report_dir, f"{report_id}.md")

    has_json = json_path.is_file()
    has_md = md_path.is_file()
    if not has_json and not has_md:
        return None, "", False

    md_text = md_path.read_text(encoding="utf-8") if has_md else ""
    structured: dict[str, Any] | None = None
    if has_json:
        try:
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                structured = loaded
                structured.setdefault("report_id", report_id)
                structured.setdefault("is_legacy_markdown_fallback", False)
            else:
                has_json = False
        except (OSError, ValueError):
            has_json = False

    if structured is None:
        structured = parse_legacy_markdown_report(report_id, md_text)
        has_json = False

    return structured, md_text, has_json


def list_eod_reports(report_dir: Path | str) -> list[dict[str, Any]]:
    """List EOD reports in `report_dir` sorted newest-first (`report_id DESC`)."""
    directory = Path(report_dir)
    if not directory.exists() or not directory.is_dir():
        return []

    ids: set[str] = set()
    for entry in directory.iterdir():
        if not entry.is_file():
            continue
        if entry.suffix not in (".md", ".json"):
            continue
        stem = entry.stem
        if REPORT_ID_RE.fullmatch(stem):
            ids.add(stem)

    items: list[dict[str, Any]] = []
    for report_id in sorted(ids, reverse=True):
        structured, _, has_json = _read_report_pair(directory, report_id)
        if structured is None:
            continue
        kpi = structured.get("kpi") if isinstance(structured.get("kpi"), dict) else {}
        pr = structured.get("pr") if isinstance(structured.get("pr"), dict) else {}
        items.append(
            {
                "report_id": report_id,
                "generated_at": structured.get("generated_at") or _generated_at_from_id(report_id),
                "verdict": structured.get("verdict") or "NO_CHANGE",
                "verdict_reason": structured.get("verdict_reason") or "",
                "winner_name": structured.get("winner_name"),
                "proposer_model": structured.get("proposer_model") or "unknown",
                "has_json": has_json,
                "net_pnl_krw": kpi.get("net_pnl_krw", 0.0),
                "total_trades": kpi.get("total_trades", 0),
                "pr_url": pr.get("pr_url"),
            }
        )
    return items


def load_eod_report(report_dir: Path | str, report_id: str) -> dict[str, Any] | None:
    """Validate `report_id` and return structured JSON + raw Markdown (with legacy `.md` fallback)."""
    safe_id = validate_report_id(report_id)
    directory = Path(report_dir)
    if not directory.exists() or not directory.is_dir():
        return None
    structured, md_text, has_json = _read_report_pair(directory, safe_id)
    if structured is None:
        return None
    return {
        "report_id": safe_id,
        "has_json": has_json,
        "verdict": structured.get("verdict") or "NO_CHANGE",
        "generated_at": structured.get("generated_at") or _generated_at_from_id(safe_id),
        "data": structured,
        "markdown": md_text,
    }
