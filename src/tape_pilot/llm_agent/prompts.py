"""Token-efficient JSON snapshot serializer and KRX tape-reading system prompt builder."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from tape_pilot.config import PresetProfile
from tape_pilot.models.decision import PersonalityPreset, TriggerEvent
from tape_pilot.models.market import FeatureSnapshot, MarketRegimeState, SupplyStatus
from tape_pilot.models.order import Position

_BASE_TAPE_READING_PROMPT = """당신은 한국 주식(KRX) 장초반 초단타(스캘핑) 호가·체결(Tape Reading) 전문 트레이더입니다.
입력된 종목은 이미 'TAPE_EARLY_BREAK'(장초반 거래량 돌파) 조건식에 포착되어 1차 수급 트리거를 통과했습니다.
당신의 유일한 임무는 압축된 호가(ob)·체결(flow)·가격(px) 스냅샷을 보고 '진짜 돌파'와 '가짜 돌파(설거지)'를 구분해 즉시 BUY, SELL, HOLD 중 하나를 JSON으로 결정하는 것입니다.

[핵심 판독 원칙 - 한국 호가창 특수성]
1. 진짜 돌파(BUY 우호):
   - KRX 상승 돌파 시 매도잔량이 매수잔량보다 많은 것(bid_ask_ratio_5가 0.3~1.3)은 자연스럽다. 핵심은 매도 1~2호가 벽을 실제 시장가 매수 체결(buy_ratio_10s >= 0.65, tps_accel >= 1.5)로 빠르게 갉아먹고 있는가다.
   - VWAP 위(vwap_gap_pct 0.3~3.5%)에서 당일 고가 부근(from_day_high_pct >= -0.5%)을 돌파·지지하며, 편입 직후(elapsed_s <= 60) 수급이 가속될 때 진입 우선순위가 높다.
2. 가짜 돌파 / 설거지(HOLD 또는 SELL):
   - 허매수 함정: bid_ask_ratio_5 >= 2.5로 매수벽만 두꺼운데 buy_ratio_10s <= 0.55이거나 고점을 못 뚫고 정체되면 설거지다. 절대 BUY 금지.
   - 과열 추격: vwap_gap_pct >= 4.0%이거나 chg_pct >= 13% 이상에서 체결강도 증가(str_delta_10s)가 둔화되면 단기 꼭지다.
   - 윗꼬리 매도 출회: from_day_high_pct <= -1.0%이면서 buy_ratio_10s가 1분 평균(buy_ratio_1m)보다 급락하면 즉시 관망(미보유) 또는 청산(보유).
3. 보유 포지션(pos != null) 관리 — 왕복 거래비용(~0.21%) 필수 고려:
   - KRX 왕복 거래비용(매수·매도 수수료 + 증권거래세 0.18%)은 약 0.21%다. 따라서 +0.0% ~ +0.35% 약수익권에서 조기 매도하면 수수료·세금 차감 후 순손실이 확정된다.
   - +0.0% ~ +0.35% 약수익 구간에서는 급락 매도폭탄(trg == POSITION_SELL_SURGE)이 아닌 이상 단순 모멘텀 둔화나 소폭 눌림만으로 절대 SELL하지 말고 HOLD로 추세 연장 및 트레일링 스탑(+0.9% 활성화, 최소 +0.30% 이익 바닥선)을 기다려라.
   - 선제 SELL은 ① 급격한 매도폭탄(POSITION_SELL_SURGE), ② 평가손실(-0.25% 이하) 동반 명확한 당일 VWAP 하향 이탈(vwap_gap_pct <= -0.30%), ③ 보유시간 240초(time_stop_sec) 이상 경과 후 추세 정체일 때만 선택하라.
   - 매수 수급이 유지되고 고점을 높이는 중이면 HOLD로 수익을 연장하라.
4. 주문 방식 및 목표치:
   - 돌파 가속이 강하고 스프레드가 1틱이면 MARKET, 매도벽 직전 눌림 대기면 LIMIT(현재가 또는 매도1호가)를 선택하라.
   - take_profit_pct는 1.0~2.5 범위, stop_loss_pct는 0.6~1.2 범위에서 변동성에 맞게 제안하라.
   - 확신이 불분명하면 무리하게 진입하지 말고 HOLD를 선택하라.
5. 보조 멀티팩터 요약([분봉]/[장세]/[수급]) 활용:
   - [분봉] 3m 정배열 + 최근 3m 고점 부근은 돌파 우호, 직전 1m 긴 윗꼬리(>=0.60)나 음봉 몸통은 추격 주의(웜업 부족 NEUTRAL/N/A는 중립).
   - [장세] RISK_ON은 돌파 우호, RISK_OFF 시 신규 BUY 금지(보유 청산은 정상 판단), NEUTRAL은 종목 수급 우선.
   - [수급] 프로그램·비차익 최근 5m 순매수 유입은 우호, 대규모 순매도 전환 시 추격 진입 자제(UNKNOWN은 중립).

[출력 규칙]
- 반드시 지정된 JSON 스키마만 출력하고 마크다운이나 부연 설명은 절대 추가하지 마라.
- reason은 핵심 근거만 담아 한국어 60자 이내로 간결하게 작성하라."""

_PRESET_GUIDANCE: dict[PersonalityPreset, str] = {
    PersonalityPreset.AGGRESSIVE: (
        "공격적 프리셋(aggressive): 진짜 돌파 시그널(매수체결 우위 + 호가 소화 가속)이 확인되면 "
        "초반 모멘텀을 놓치지 않도록 적극 진입하되, 설거지 패턴과 보유 중 매도폭탄은 가차 없이 차단/청산하라."
    ),
    PersonalityPreset.NEUTRAL: (
        "중립 프리셋(neutral): 호가 소화와 VWAP 지지, 1분 고점 돌파가 균형 있게 확인되는 구간만 선별 진입하고 "
        "애매한 추격 구간은 HOLD로 넘겨라."
    ),
    PersonalityPreset.CONSERVATIVE: (
        "보수적 프리셋(conservative): 확실한 매도벽 돌파, 뚜렷한 VWAP 상단 안착, 높은 10초 매수체결 비중이 "
        "모두 겹치는 최상급 셋업에만 진입하고 조금이라도 흔들리면 HOLD 또는 조기 SELL하라."
    ),
}


def build_system_prompt(
    preset: PersonalityPreset,
    preset_profile: PresetProfile,
) -> str:
    """Build the TAPE_EARLY_BREAK KRX tape-reading prompt with active preset guidance."""
    preset_block = (
        f"\n\n[현재 매매 성향 프리셋: {preset.value.upper()}]\n"
        f"- 진입 지침: {_PRESET_GUIDANCE[preset]}\n"
        f"- 스타일 요약: {preset_profile.prompt_style}\n"
        f"- 기준 confidence 하한: {preset_profile.min_confidence:.2f}, "
        f"기본 목표 익절/손절 참고치: +{preset_profile.default_take_profit_pct:.1f}% / "
        f"-{preset_profile.default_stop_loss_pct:.1f}%"
    )
    return f"{_BASE_TAPE_READING_PROMPT}{preset_block}"


def serialize_decision_context(
    snapshot: FeatureSnapshot,
    *,
    trigger_event: TriggerEvent | None = None,
    position: Position | None = None,
    available_cash_krw: int = 0,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Serialize FeatureSnapshot + Position + cash into a compact dict for LLM prompts.

    Top-level keys: sym, src, elapsed_s, reentry, trg, px, ob, flow, pos, cash_krw.
    """
    ob = snapshot.orderbook
    flow = snapshot.trade_flow
    px = snapshot.price_context
    ref = now or snapshot.timestamp or datetime.now(UTC)

    pos_payload: dict[str, Any] | None = None
    if position is not None:
        ref_price = float(px.last_price) if px.last_price > 0 else position.entry_avg_price
        held_sec = max(0.0, (ref - position.opened_at).total_seconds())
        pos_payload = {
            "qty": position.quantity,
            "avg_px": round(position.entry_avg_price, 1),
            "pnl_pct": round(position.unrealized_pnl_pct(ref_price), 3),
            "hwm": round(position.high_water_mark, 1),
            "dd_pct": round(position.drawdown_from_peak_pct(ref_price), 3),
            "tp_pct": position.take_profit_pct,
            "sl_pct": position.stop_loss_pct,
            "held_s": round(held_sec, 1),
        }

    bid_wall_compact = (
        {
            "lv": ob.bid_wall.level,
            "px": ob.bid_wall.price,
            "qty": ob.bid_wall.quantity,
            "mul": ob.bid_wall.multiplier,
        }
        if ob.bid_wall
        else None
    )
    ask_wall_compact = (
        {
            "lv": ob.ask_wall.level,
            "px": ob.ask_wall.price,
            "qty": ob.ask_wall.quantity,
            "mul": ob.ask_wall.multiplier,
        }
        if ob.ask_wall
        else None
    )

    return {
        "sym": snapshot.symbol,
        "src": snapshot.detection_source or "unknown",
        "elapsed_s": round(snapshot.detected_elapsed_sec, 1),
        "reentry": snapshot.reentry_count,
        "trg": trigger_event.trigger_type.value if trigger_event is not None else "MANUAL",
        "px": {
            "last": px.last_price,
            "vwap": round(px.vwap, 1),
            "vwap_gap_pct": round(px.vwap_deviation_pct, 2),
            "chg_pct": round(px.change_pct, 2) if px.change_pct is not None else None,
            "high_1m": px.high_1m,
            "from_high_1m_pct": round(px.from_high_1m_pct, 2),
            "day_high": px.day_high,
            "from_day_high_pct": round(px.from_day_high_pct, 2),
            "brk_1m_hi": px.breakout_1m_high,
        },
        "ob": {
            "bid1": ob.best_bid,
            "ask1": ob.best_ask,
            "bid_qty_3": ob.bid_total_3,
            "bid_qty_5": ob.bid_total_5,
            "ask_qty_5": ob.ask_total_5,
            "bid_ask_ratio_5": round(ob.bid_ask_ratio_5, 2),
            "imbalance_5": round(ob.imbalance_5, 3),
            "spread_ticks": ob.spread_ticks,
            "bid_wall": bid_wall_compact,
            "ask_wall": ask_wall_compact,
        },
        "flow": {
            "ticks_10s": flow.tick_count_10s,
            "buy_10s": flow.buy_vol_10s,
            "sell_10s": flow.sell_vol_10s,
            "buy_ratio_10s": round(flow.buy_vol_ratio_10s, 3),
            "buy_ratio_1m": round(flow.buy_vol_ratio_1m, 3),
            "str_10s": round(flow.exec_strength_10s, 1),
            "str_1m": round(flow.exec_strength_1m, 1),
            "str_delta_10s": round(flow.exec_strength_diff_10s, 1),
            "tps_10s": round(flow.ticks_per_sec_10s, 2),
            "tps_accel": round(flow.tick_acceleration, 2),
        },
        "pos": pos_payload,
        "cash_krw": int(available_cash_krw),
    }


def serialize_decision_json(
    snapshot: FeatureSnapshot,
    *,
    trigger_event: TriggerEvent | None = None,
    position: Position | None = None,
    available_cash_krw: int = 0,
    now: datetime | None = None,
) -> str:
    """Serialize decision context as compact single-line JSON to minimize input tokens."""
    ctx = serialize_decision_context(
        snapshot,
        trigger_event=trigger_event,
        position=position,
        available_cash_krw=available_cash_krw,
        now=now,
    )
    return json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))


def _format_krw_eok(amount_krw: int | None) -> str:
    if amount_krw is None:
        return "UNKNOWN"
    return f"{amount_krw / 100_000_000:+.1f}억"


def format_multifactor_summary(snapshot: FeatureSnapshot) -> str:
    """Render the exact 3-line compressed multi-factor summary for Stage-2 LLM injection.

    Never passes raw candle or supply arrays to keep `gemini-helium` latency <= 5s.
    """
    c = snapshot.candles
    if c.trend_3m_label == "UPTREND":
        trend_kr = "정배열"
    elif c.trend_3m_label == "DOWNTREND":
        trend_kr = "역배열"
    else:
        trend_kr = "NEUTRAL"

    dist_3m_str = f"{c.dist_from_3m_high_pct:+.2f}%" if c.dist_from_3m_high_pct is not None else "N/A"
    wick_str = f"{c.last_1m_upper_wick_ratio:.2f}" if c.last_1m_upper_wick_ratio is not None else "N/A"
    body_str = f"{c.last_1m_body_pct:+.2f}%" if c.last_1m_body_pct is not None else "N/A"
    line_candles = (
        f"[분봉] 3m 추세={trend_kr}, 최근3m고점대비={dist_3m_str}, "
        f"직전1m윗꼬리={wick_str}, 직전1m몸통={body_str}"
    )

    r = snapshot.market_regime
    if r is None:
        regime_label = MarketRegimeState.NEUTRAL.value
        chg_5m_str = "N/A"
        day_chg_str = "N/A"
    else:
        regime_label = r.regime.value
        chg_5m_str = f"{r.regime_5m_change_pct:+.2f}%" if r.regime_5m_change_pct is not None else "N/A"
        day_chg_str = f"{r.regime_day_change_pct:+.2f}%" if r.regime_day_change_pct is not None else "N/A"
    line_regime = f"[장세] 시장레짐={regime_label}, 5m변화율={chg_5m_str}, 당일={day_chg_str}"

    s = snapshot.program_supply
    if s is None or s.status != SupplyStatus.AVAILABLE or s.is_stale:
        line_supply = "[수급] 프로그램=UNKNOWN, 비차익=UNKNOWN, 최근5m증감=UNKNOWN"
    else:
        arb_part = (
            f"차익={_format_krw_eok(s.arb_net_buy_krw)}, "
            if s.arb_net_buy_krw is not None
            else ""
        )
        line_supply = (
            f"[수급] 프로그램={_format_krw_eok(s.program_net_buy_krw)}, "
            f"{arb_part}"
            f"비차익={_format_krw_eok(s.non_arb_net_buy_krw)}, "
            f"최근5m증감={_format_krw_eok(s.program_delta_5m_krw)}"
        )

    return f"{line_candles}\n{line_regime}\n{line_supply}"


def serialize_multifactor_context(snapshot: FeatureSnapshot) -> dict[str, Any]:
    """Serialize structured multi-factor telemetry (candles, regime, supply) for SQLite context_json."""
    c = snapshot.candles
    r = snapshot.market_regime
    s = snapshot.program_supply
    return {
        "candles": {
            "bars_1m_count": c.bars_1m_count,
            "bars_3m_count": c.bars_3m_count,
            "ema5_3m": c.ema5_3m,
            "ema20_3m": c.ema20_3m,
            "is_3m_uptrend": c.is_3m_uptrend,
            "trend_3m_label": c.trend_3m_label,
            "recent_3m_high": c.recent_3m_high,
            "dist_from_3m_high_pct": c.dist_from_3m_high_pct,
            "last_1m_upper_wick_ratio": c.last_1m_upper_wick_ratio,
            "last_1m_body_pct": c.last_1m_body_pct,
        },
        "market_regime": (
            {
                "regime": r.regime.value,
                "source": r.source,
                "index_value": r.index_value,
                "regime_5m_change_pct": r.regime_5m_change_pct,
                "regime_day_change_pct": r.regime_day_change_pct,
                "is_stale": r.is_stale,
                "reason": r.reason,
            }
            if r is not None
            else None
        ),
        "program_supply": (
            {
                "status": s.status.value,
                "source": s.source,
                "program_net_buy_krw": s.program_net_buy_krw,
                "non_arb_net_buy_krw": s.non_arb_net_buy_krw,
                "arb_net_buy_krw": s.arb_net_buy_krw,
                "program_delta_5m_krw": s.program_delta_5m_krw,
                "is_stale": s.is_stale,
            }
            if s is not None
            else None
        ),
    }


def build_llm_user_prompt(
    snapshot: FeatureSnapshot,
    *,
    trigger_event: TriggerEvent | None = None,
    position: Position | None = None,
    available_cash_krw: int = 0,
    now: datetime | None = None,
) -> str:
    """Combine single-line compact JSON snapshot with the 3-line multi-factor summary."""
    compact_json = serialize_decision_json(
        snapshot,
        trigger_event=trigger_event,
        position=position,
        available_cash_krw=available_cash_krw,
        now=now,
    )
    summary_lines = format_multifactor_summary(snapshot)
    return f"{compact_json}\n{summary_lines}"
