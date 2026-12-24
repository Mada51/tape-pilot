"""Synthetic KRX intraday scalping replay scenarios (A: Breakout Profit, B: Fake Wash Blocked, C: False Breakout Hard SL)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from tape_pilot.models.krx_tick import step_price_by_ticks

_KST = timezone(timedelta(hours=9))


def _cond_record(
    *,
    ts: datetime,
    symbol: str,
    action: str = "I",
    condition_name: str = "TAPE_EARLY_BREAK",
    seq: str = "0",
) -> dict[str, Any]:
    return {
        "ts": ts.isoformat(),
        "type": "02",
        "item": f"A{symbol}",
        "condition_name": condition_name,
        "seq": seq,
        "action": action,
        "is_initial": action == "SNAPSHOT",
    }


def _ob_record(
    *,
    ts: datetime,
    symbol: str,
    bid1: int,
    ask1: int,
    bid_qtys: tuple[int, int, int, int, int],
    ask_qtys: tuple[int, int, int, int, int],
) -> dict[str, Any]:
    values: dict[str, str] = {}
    ask_p = ask1
    for i in range(5):
        values[str(41 + i)] = f"+{ask_p}"
        values[str(61 + i)] = str(ask_qtys[i])
        ask_p = step_price_by_ticks(ask_p, 1)

    bid_p = bid1
    for i in range(5):
        values[str(51 + i)] = f"+{bid_p}"
        values[str(71 + i)] = str(bid_qtys[i])
        bid_p = step_price_by_ticks(bid_p, -1)

    values["121"] = str(sum(ask_qtys))
    values["125"] = str(sum(bid_qtys))
    return {
        "ts": ts.isoformat(),
        "type": "0D",
        "item": f"A{symbol}",
        "values": values,
    }


def _tick_record(
    *,
    ts: datetime,
    symbol: str,
    price: int,
    signed_vol: str,
    change_pct: float = 4.2,
    cum_volume: int = 100_000,
    cum_value_krw: int | None = None,
    session_open: int = 0,
    session_high: int = 0,
    session_low: int = 0,
) -> dict[str, Any]:
    # Kiwoom 0B FID 14 is cumulative trading value in million KRW (백만원)
    total_value_krw = cum_value_krw if cum_value_krw is not None else (cum_volume * price)
    cum_value_million_krw = max(1, total_value_krw // 1_000_000)
    values: dict[str, str] = {
        "10": f"+{price}",
        "15": signed_vol,
        "12": f"+{change_pct:.2f}" if change_pct >= 0 else f"{change_pct:.2f}",
        "13": str(cum_volume),
        "14": str(cum_value_million_krw),
    }
    if session_open > 0:
        values["16"] = f"+{session_open}"
    if session_high > 0:
        values["17"] = f"+{session_high}"
    if session_low > 0:
        values["18"] = f"+{session_low}"
    return {
        "ts": ts.isoformat(),
        "type": "0B",
        "item": f"A{symbol}",
        "values": values,
    }


def build_scenario_a_breakout_profit(
    *,
    symbol: str = "005930",
    base_kst: datetime | None = None,
) -> list[dict[str, Any]]:
    """Scenario A (진짜 돌파 익절):
    TAPE_EARLY_BREAK 편입 -> 5s 웜업 -> 매도벽 시장가 소화 돌파 -> BUY -> +0.9% 돌파(트레일링 활성화) -> TRAILING_STOP 익절.
    """
    t0 = base_kst or datetime(2026, 12, 23, 9, 5, 0, tzinfo=_KST)
    records: list[dict[str, Any]] = []

    # 1. Condition insert at 09:05:00 KST
    records.append(_cond_record(ts=t0, symbol=symbol, action="I"))
    # Balanced KRX rising orderbook (bid_ask_ratio_5 = 0.85, spread = 1 tick)
    records.append(
        _ob_record(
            ts=t0 + timedelta(milliseconds=100),
            symbol=symbol,
            bid1=70_000,
            ask1=70_100,
            bid_qtys=(3_500, 3_500, 3_500, 3_500, 3_000),
            ask_qtys=(5_000, 4_000, 4_000, 3_500, 3_500),
        )
    )

    # 2. 5-second warmup ticks (t0+0.5s .. t0+4.5s) anchoring intraday VWAP near 70,000
    warmup_specs = [
        (0.5, 70_000, "+2500"),
        (1.0, 70_000, "-1000"),
        (1.5, 70_000, "+2500"),
        (2.0, 70_100, "+800"),
        (2.5, 70_000, "-800"),
        (3.0, 70_000, "+2000"),
        (3.5, 70_100, "+600"),
        (4.0, 70_000, "-600"),
        (4.5, 70_100, "+700"),
    ]
    cum_v = 100_000
    cum_val = cum_v * 70_000
    s_open = 69_500
    s_high = 70_100
    s_low = 69_200
    for sec, px, sv in warmup_specs:
        vol = abs(int(sv))
        cum_v += vol
        cum_val += vol * px
        s_high = max(s_high, px)
        s_low = min(s_low, px)
        records.append(
            _tick_record(
                ts=t0 + timedelta(seconds=sec),
                symbol=symbol,
                price=px,
                signed_vol=sv,
                change_pct=4.1,
                cum_volume=cum_v,
                cum_value_krw=cum_val,
                session_open=s_open,
                session_high=s_high,
                session_low=s_low,
            )
        )

    # 3. Breakout burst after 5s warmup (t0+5.2s .. t0+7.4s):
    #    ask wall swept by market buys -> last=70,500 (+0.69% above VWAP), tps>=2.0, buy_ratio>=0.78
    records.append(
        _ob_record(
            ts=t0 + timedelta(seconds=5.1),
            symbol=symbol,
            bid1=70_400,
            ask1=70_500,
            bid_qtys=(4_000, 3_800, 3_500, 3_500, 3_200),
            ask_qtys=(6_000, 4_000, 4_000, 3_500, 3_500),
        )
    )
    burst_offsets = [5.2, 5.4, 5.6, 5.8, 6.0, 6.2, 6.4, 6.6, 6.8, 7.0, 7.2, 7.4]
    for idx, sec in enumerate(burst_offsets):
        px = 70_400 if idx < 8 else 70_500
        sv = "+350" if idx % 5 != 4 else "-80"
        vol = abs(int(sv))
        cum_v += vol
        cum_val += vol * px
        s_high = max(s_high, px)
        records.append(
            _tick_record(
                ts=t0 + timedelta(seconds=sec),
                symbol=symbol,
                price=px,
                signed_vol=sv,
                change_pct=4.8,
                cum_volume=cum_v,
                cum_value_krw=cum_val,
                session_open=s_open,
                session_high=s_high,
                session_low=s_low,
            )
        )

    # 4. Post-entry rally: crosses +0.9% (71,200 -> arms trailing stop) and peaks at 71,500 (+1.42%)
    rally_steps = [
        (10.0, 70_700, 70_800, "+400"),
        (13.0, 71_000, 71_100, "+600"),
        (16.0, 71_200, 71_300, "+700"),
        (19.0, 71_400, 71_500, "+800"),
    ]
    for sec, b1, a1, sv in rally_steps:
        vol = abs(int(sv))
        cum_v += vol
        cum_val += vol * a1
        s_high = max(s_high, a1)
        records.append(
            _ob_record(
                ts=t0 + timedelta(seconds=sec - 0.1),
                symbol=symbol,
                bid1=b1,
                ask1=a1,
                bid_qtys=(4_500, 4_000, 3_500, 3_500, 3_000),
                ask_qtys=(4_000, 4_000, 4_000, 3_500, 3_500),
            )
        )
        records.append(
            _tick_record(
                ts=t0 + timedelta(seconds=sec),
                symbol=symbol,
                price=a1,
                signed_vol=sv,
                change_pct=6.2,
                cum_volume=cum_v,
                cum_value_krw=cum_val,
                session_open=s_open,
                session_high=s_high,
                session_low=s_low,
            )
        )

    # 5. Pullback from peak 71,500 by -0.56% to 71,100 (>= 0.45% trailing_stop_pct & >= +0.85% gross profit)
    #    -> PositionMonitor fires 0ms TRAILING_STOP MARKET sell filling at bid1=71,100!
    records.append(
        _ob_record(
            ts=t0 + timedelta(seconds=21.9),
            symbol=symbol,
            bid1=71_100,
            ask1=71_200,
            bid_qtys=(4_000, 3_500, 3_500, 3_000, 3_000),
            ask_qtys=(5_000, 4_500, 4_000, 3_500, 3_500),
        )
    )
    cum_v += 300
    cum_val += 300 * 71_100
    records.append(
        _tick_record(
            ts=t0 + timedelta(seconds=22.0),
            symbol=symbol,
            price=71_100,
            signed_vol="-300",
            change_pct=5.6,
            cum_volume=cum_v,
            cum_value_krw=cum_val,
            session_open=s_open,
            session_high=s_high,
            session_low=s_low,
        )
    )

    return records


def build_scenario_b_fake_wash(
    *,
    symbol: str = "000660",
    base_kst: datetime | None = None,
) -> list[dict[str, Any]]:
    """Scenario B (허매수 설거지 차단):
    TAPE_EARLY_BREAK 편입 -> 매수벽만 두껍고 매도체결 우위 (bid_ask_ratio_5 = 4.5 > 3.5, buy_ratio < 0.55)
    -> Stage-1 fake_bid_wall_wash 사전 차단 게이트로 매수 0건.
    """
    t0 = base_kst or datetime(2026, 12, 23, 9, 7, 0, tzinfo=_KST)
    records: list[dict[str, Any]] = []

    records.append(_cond_record(ts=t0, symbol=symbol, action="I"))
    # Huge fake bid wall: bid_total_5 = 45,000 vs ask_total_5 = 10,000 -> bid_ask_ratio_5 = 4.5 > 3.5!
    records.append(
        _ob_record(
            ts=t0 + timedelta(milliseconds=100),
            symbol=symbol,
            bid1=180_200,
            ask1=180_300,
            bid_qtys=(12_000, 15_000, 8_000, 5_000, 5_000),
            ask_qtys=(2_000, 2_000, 2_000, 2_000, 2_000),
        )
    )

    # Anchor intraday VWAP at ~179,500 so vwap_gap (~+0.37% >= 0.15%) passes gate #3
    # and explicitly hits gate #4 fake_bid_wall_wash
    cum_v = 80_000
    cum_val = cum_v * 179_500
    s_open = 179_000
    s_high = 180_500
    s_low = 178_800
    cum_v += 3_000
    cum_val += 3_000 * 180_000
    records.append(
        _tick_record(
            ts=t0 + timedelta(seconds=0.3),
            symbol=symbol,
            price=180_000,
            signed_vol="+3000",
            change_pct=5.1,
            cum_volume=cum_v,
            cum_value_krw=cum_val,
            session_open=s_open,
            session_high=s_high,
            session_low=s_low,
        )
    )

    # Heavy seller-initiated distribution onto fake bid wall over 12 seconds (buy_ratio ~ 0.14 < 0.55)
    for i in range(24):
        sec = 0.8 + i * 0.45
        sv = "+150" if i % 4 == 0 else "-400"
        px = 180_200 if i < 20 else 180_300
        vol = abs(int(sv))
        cum_v += vol
        cum_val += vol * px
        records.append(
            _tick_record(
                ts=t0 + timedelta(seconds=sec),
                symbol=symbol,
                price=px,
                signed_vol=sv,
                change_pct=5.2,
                cum_volume=cum_v,
                cum_value_krw=cum_val,
                session_open=s_open,
                session_high=s_high,
                session_low=s_low,
            )
        )

    return records


def build_scenario_c_false_breakout_sl(
    *,
    symbol: str = "035420",
    base_kst: datetime | None = None,
) -> list[dict[str, Any]]:
    """Scenario C (거짓 돌파 하드 손절):
    TAPE_EARLY_BREAK 편입 -> 돌파 BUY -> 직후 급락 -> PositionMonitor가 LLM 대기 없이 0ms HARD_SL 즉시 손절.
    """
    t0 = base_kst or datetime(2026, 12, 23, 9, 9, 0, tzinfo=_KST)
    records: list[dict[str, Any]] = []

    records.append(_cond_record(ts=t0, symbol=symbol, action="I"))
    records.append(
        _ob_record(
            ts=t0 + timedelta(milliseconds=100),
            symbol=symbol,
            bid1=200_000,
            ask1=200_500,
            bid_qtys=(2_000, 2_000, 2_000, 1_500, 1_500),
            ask_qtys=(3_000, 2_500, 2_000, 2_000, 2_000),
        )
    )

    # 1. 5s warmup ticks anchoring intraday VWAP near 200,000
    cum_v = 50_000
    cum_val = cum_v * 200_000
    s_open = 199_000
    s_high = 200_500
    s_low = 198_500
    for idx in range(10):
        sec = 0.4 + idx * 0.45
        sv = "+1800" if idx % 3 != 2 else "-600"
        px = 200_000 if idx < 8 else 200_500
        vol = abs(int(sv))
        cum_v += vol
        cum_val += vol * px
        s_high = max(s_high, px)
        records.append(
            _tick_record(
                ts=t0 + timedelta(seconds=sec),
                symbol=symbol,
                price=px,
                signed_vol=sv,
                change_pct=3.8,
                cum_volume=cum_v,
                cum_value_krw=cum_val,
                session_open=s_open,
                session_high=s_high,
                session_low=s_low,
            )
        )

    # 2. Breakout burst after 5s warmup (t0+5.2s .. t0+7.2s) -> BUY fills at ask1=201,500 (+0.7% over VWAP)
    records.append(
        _ob_record(
            ts=t0 + timedelta(seconds=5.1),
            symbol=symbol,
            bid1=201_000,
            ask1=201_500,
            bid_qtys=(2_500, 2_500, 2_000, 2_000, 1_500),
            ask_qtys=(3_500, 2_500, 2_500, 2_000, 2_000),
        )
    )
    for idx in range(12):
        sec = 5.2 + idx * 0.18
        px = 201_500 if idx >= 6 else 201_000
        sv = "+300" if idx % 5 != 4 else "-60"
        vol = abs(int(sv))
        cum_v += vol
        cum_val += vol * px
        s_high = max(s_high, px)
        records.append(
            _tick_record(
                ts=t0 + timedelta(seconds=sec),
                symbol=symbol,
                price=px,
                signed_vol=sv,
                change_pct=4.5,
                cum_volume=cum_v,
                cum_value_krw=cum_val,
                session_open=s_open,
                session_high=s_high,
                session_low=s_low,
            )
        )

    # 3. Immediate air-pocket reversal (t0+8.5s): drops from 201,500 -> 199,500 (-0.99% <= -0.80% SL)
    #    PositionMonitor catches HARD_SL at 0ms BEFORE TriggerEngine/LLM ever runs!
    records.append(
        _ob_record(
            ts=t0 + timedelta(seconds=8.4),
            symbol=symbol,
            bid1=199_500,
            ask1=200_000,
            bid_qtys=(1_000, 1_000, 1_000, 1_000, 1_000),
            ask_qtys=(6_000, 5_000, 4_000, 4_000, 4_000),
        )
    )
    cum_v += 1_200
    cum_val += 1_200 * 199_500
    records.append(
        _tick_record(
            ts=t0 + timedelta(seconds=8.5),
            symbol=symbol,
            price=199_500,
            signed_vol="-1200",
            change_pct=3.5,
            cum_volume=cum_v,
            cum_value_krw=cum_val,
            session_open=s_open,
            session_high=s_high,
            session_low=s_low,
        )
    )

    return records


def build_all_scenarios() -> list[dict[str, Any]]:
    """Combine Scenarios A, B, and C in chronological intraday order."""
    combined = (
        build_scenario_a_breakout_profit()
        + build_scenario_b_fake_wash()
        + build_scenario_c_false_breakout_sl()
    )
    combined.sort(key=lambda r: r["ts"])
    return combined


def write_jsonl(records: list[dict[str, Any]], path: Path | str) -> Path:
    """Write replay records to a JSONL file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fp:
        for rec in records:
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return target


def generate_default_replay_files(replay_dir: Path | str = Path("data/replays")) -> dict[str, Path]:
    """Generate and persist Scenario A, B, C, and combined JSONL files under `data/replays/`."""
    base = Path(replay_dir)
    return {
        "scenario_a": write_jsonl(build_scenario_a_breakout_profit(), base / "scenario_a_breakout_tp.jsonl"),
        "scenario_b": write_jsonl(build_scenario_b_fake_wash(), base / "scenario_b_fake_wash.jsonl"),
        "scenario_c": write_jsonl(build_scenario_c_false_breakout_sl(), base / "scenario_c_false_breakout_sl.jsonl"),
        "all": write_jsonl(build_all_scenarios(), base / "sample_all_scenarios.jsonl"),
    }
