"""Deterministic pre-trade RiskManager gating all LLM BUY/SELL decisions."""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, time, timedelta, timezone

from pydantic import BaseModel

from tape_pilot.config import StrategyConfig
from tape_pilot.models.decision import ActionType, LLMDecision, OrderType, TriggerType
from tape_pilot.models.krx_tick import round_to_tick
from tape_pilot.models.market import ExchangeType, FeatureSnapshot, MarketRegimeState
from tape_pilot.models.order import (
    CloseReason,
    OrderIntent,
    OrderSide,
    Position,
    PositionState,
)
from tape_pilot.models.symbol import normalize_symbol

logger = logging.getLogger(__name__)
_KST = timezone(timedelta(hours=9))


class RiskCheckResult(BaseModel):
    """Outcome of RiskManager validation recorded in SQLite `llm_decisions`."""

    approved: bool
    reject_reason: str | None = None
    intent: OrderIntent | None = None


class RiskManager:
    """Hard deterministic pre-trade safety layer overriding LLM suggestions whenever unsafe.

    Enforces:
    1. Active preset confidence floor (aggressive 0.60 / neutral 0.70 / conservative 0.80)
    2. Max concurrent positions (default 3), max daily trades (default 12), & allocation clamping (20%)
    3. Daily cumulative loss circuit breaker (default -5.0%; blocks BUY, allows SELL)
    4. KRX entry trading window (09:02 ~ 15:15), blackout windows (11:30-14:00), and EOD close (15:18)
    5. Per-symbol duplicate position / pending buy/sell lock & weak-profit cost-barrier exit guard
    6. 2023 KRX tick-size rounding & >= 1 share / min order amount guard
    """

    def __init__(self, strategy: StrategyConfig) -> None:
        self._strategy = strategy
        self._active_trade_date: date | None = None
        self._circuit_breaker_tripped: bool = False

    @property
    def strategy(self) -> StrategyConfig:
        return self._strategy

    @property
    def active_trade_date(self) -> date | None:
        return self._active_trade_date

    @property
    def circuit_breaker_tripped(self) -> bool:
        return self._circuit_breaker_tripped

    def reset_daily(self, *, trade_date: date | None = None) -> None:
        """Reset intraday circuit-breaker state for a new KST trade date."""
        self._circuit_breaker_tripped = False
        self._active_trade_date = trade_date

    def ensure_trade_date(self, current_kst_date: date) -> bool:
        """Reset circuit-breaker tracking when the KST calendar date advances."""
        if self._active_trade_date is None:
            self._active_trade_date = current_kst_date
            return False
        if current_kst_date != self._active_trade_date:
            logger.info(
                "RiskManager KST date rollover: %s -> %s (resetting circuit breaker state)",
                self._active_trade_date.isoformat(),
                current_kst_date.isoformat(),
            )
            self.reset_daily(trade_date=current_kst_date)
            return True
        return False

    def clamp_take_profit_pct(self, proposed_pct: float | None) -> float:
        risk = self._strategy.risk
        base = (
            proposed_pct
            if proposed_pct is not None and proposed_pct > 0
            else self._strategy.active_preset.default_take_profit_pct
        )
        return round(min(risk.max_take_profit_pct, max(risk.min_take_profit_pct, base)), 4)

    def clamp_stop_loss_pct(self, proposed_pct: float | None) -> float:
        risk = self._strategy.risk
        base = (
            proposed_pct
            if proposed_pct is not None and proposed_pct > 0
            else self._strategy.active_preset.default_stop_loss_pct
        )
        return round(min(risk.max_stop_loss_pct, max(risk.min_stop_loss_pct, base)), 4)

    def is_circuit_breaker_tripped(
        self,
        *,
        daily_realized_pnl_krw: float,
        total_equity_krw: int,
        daily_unrealized_pnl_krw: float = 0.0,
    ) -> tuple[bool, float]:
        """Return `(is_tripped, daily_pnl_pct)` against `risk.daily_max_loss_pct`."""
        if total_equity_krw <= 0:
            self._circuit_breaker_tripped = False
            return False, 0.0
        total_pnl = daily_realized_pnl_krw + daily_unrealized_pnl_krw
        pnl_pct = (total_pnl / total_equity_krw) * 100.0
        tripped = pnl_pct <= self._strategy.risk.daily_max_loss_pct
        self._circuit_breaker_tripped = tripped
        return tripped, round(pnl_pct, 3)

    def is_eod_force_close_time(self, now_kst: time | None = None) -> bool:
        """Return True at or after KRX EOD force-close cutoff (default 15:18)."""
        current = now_kst or datetime.now(_KST).time()
        return current >= self._strategy.risk.force_close

    def evaluate_decision(
        self,
        *,
        decision: LLMDecision,
        snapshot: FeatureSnapshot,
        available_cash_krw: int,
        total_equity_krw: int,
        daily_realized_pnl_krw: float,
        open_positions: dict[str, Position],
        pending_buy_symbols: set[str] | None = None,
        pending_sell_symbols: set[str] | None = None,
        daily_unrealized_pnl_krw: float = 0.0,
        daily_trade_count: int = 0,
        trigger_type: TriggerType | None = None,
        now: datetime | None = None,
        now_kst: time | None = None,
        decision_id: int | None = None,
    ) -> RiskCheckResult:
        """Validate an LLMDecision and return either a reject reason or a risk-approved OrderIntent."""
        if now is not None:
            ref_utc = now if now.tzinfo is not None else now.replace(tzinfo=UTC)
            self.ensure_trade_date(ref_utc.astimezone(_KST).date())
        if decision.action == ActionType.HOLD:
            return RiskCheckResult(approved=False, reject_reason="action_hold")

        symbol = normalize_symbol(snapshot.symbol)
        min_conf = self._strategy.active_preset.min_confidence
        if decision.confidence < min_conf:
            reason = (
                f"confidence_below_preset({decision.confidence:.2f}<{min_conf:.2f}, "
                f"preset={self._strategy.preset.value})"
            )
            logger.info("[%s] Risk rejected: %s", symbol, reason)
            return RiskCheckResult(approved=False, reject_reason=reason)

        if decision.action == ActionType.SELL:
            return self._evaluate_sell(
                symbol=symbol,
                decision=decision,
                snapshot=snapshot,
                open_positions=open_positions,
                pending_buy_symbols=pending_buy_symbols or set(),
                pending_sell_symbols=pending_sell_symbols or set(),
                trigger_type=trigger_type,
                now=now,
                decision_id=decision_id,
            )

        return self._evaluate_buy(
            symbol=symbol,
            decision=decision,
            snapshot=snapshot,
            available_cash_krw=available_cash_krw,
            total_equity_krw=total_equity_krw,
            daily_realized_pnl_krw=daily_realized_pnl_krw,
            daily_unrealized_pnl_krw=daily_unrealized_pnl_krw,
            daily_trade_count=daily_trade_count,
            open_positions=open_positions,
            pending_buy_symbols=pending_buy_symbols or set(),
            now_kst=now_kst,
            decision_id=decision_id,
        )

    def _evaluate_sell(
        self,
        *,
        symbol: str,
        decision: LLMDecision,
        snapshot: FeatureSnapshot,
        open_positions: dict[str, Position],
        pending_buy_symbols: set[str],
        pending_sell_symbols: set[str],
        trigger_type: TriggerType | None,
        now: datetime | None,
        decision_id: int | None,
    ) -> RiskCheckResult:
        # Circuit breaker and entry window NEVER block closing an existing position!
        norm_pending_buy = {normalize_symbol(s) for s in pending_buy_symbols}
        if symbol in norm_pending_buy:
            return RiskCheckResult(approved=False, reject_reason="pending_buy_order_in_progress")
        norm_pending_sell = {normalize_symbol(s) for s in pending_sell_symbols}
        if symbol in norm_pending_sell:
            return RiskCheckResult(approved=False, reject_reason="pending_sell_order_in_progress")
        pos = open_positions.get(symbol)
        if pos is None:
            return RiskCheckResult(approved=False, reject_reason="no_open_position_to_sell")
        if pos.state != PositionState.OPEN:
            return RiskCheckResult(
                approved=False,
                reject_reason=f"position_already_{pos.state.value.lower()}",
            )

        expected_price = (
            snapshot.orderbook.best_bid
            or snapshot.price_context.last_price
            or int(round(pos.entry_avg_price))
        )
        if expected_price <= 0:
            return RiskCheckResult(approved=False, reject_reason="invalid_reference_price")

        # Cost-aware weak-profit exit guard: block premature LLM_SELL in [0.0%, +0.35%] unless SELL_SURGE or time-stop
        guard_pct = self._strategy.risk.llm_sell_weak_profit_guard_pct
        if (
            guard_pct > 0.0
            and trigger_type is not None
            and trigger_type != TriggerType.POSITION_SELL_SURGE
        ):
            ref_ts = now or snapshot.timestamp or datetime.now(UTC)
            ref_utc = ref_ts if ref_ts.tzinfo is not None else ref_ts.replace(tzinfo=UTC)
            opened_utc = (
                pos.opened_at
                if pos.opened_at.tzinfo is not None
                else pos.opened_at.replace(tzinfo=UTC)
            )
            held_sec = max(0.0, (ref_utc - opened_utc).total_seconds())
            pnl_pct = pos.unrealized_pnl_pct(float(expected_price))
            if 0.0 <= pnl_pct <= guard_pct and held_sec < self._strategy.triggers.time_stop_sec:
                reason = (
                    f"weak_profit_below_cost_guard(pnl={pnl_pct:+.2f}%<=+{guard_pct:.2f}%, "
                    f"trg={trigger_type.value})"
                )
                logger.info("[%s] Risk rejected SELL: %s", symbol, reason)
                return RiskCheckResult(approved=False, reject_reason=reason)

        if decision.order_type == OrderType.LIMIT:
            raw_limit = decision.limit_price if decision.limit_price > 0 else expected_price
            limit_price = round_to_tick(raw_limit, mode="ceil")
        else:
            limit_price = 0

        intent = OrderIntent(
            symbol=symbol,
            side=OrderSide.SELL,
            order_type=decision.order_type,
            quantity=pos.quantity,
            limit_price=limit_price,
            expected_price=expected_price,
            exchange=ExchangeType.KRX,
            detection_source=pos.detection_source,
            decision_id=decision_id,
            close_reason=CloseReason.LLM_SELL,
            reason=decision.reason,
        )
        return RiskCheckResult(approved=True, intent=intent)

    def _evaluate_buy(
        self,
        *,
        symbol: str,
        decision: LLMDecision,
        snapshot: FeatureSnapshot,
        available_cash_krw: int,
        total_equity_krw: int,
        daily_realized_pnl_krw: float,
        daily_unrealized_pnl_krw: float,
        daily_trade_count: int,
        open_positions: dict[str, Position],
        pending_buy_symbols: set[str],
        now_kst: time | None,
        decision_id: int | None,
    ) -> RiskCheckResult:
        risk = self._strategy.risk

        # Gate 1b: Defense-in-depth fallback watchlist trading block
        if (
            not self._strategy.screener.allow_fallback_trading
            and snapshot.detection_source == "fallback"
        ):
            reason = "fallback_trading_disabled"
            logger.info("[%s] Risk rejected: %s", symbol, reason)
            return RiskCheckResult(approved=False, reject_reason=reason)

        # Gate 1c: Defense-in-depth broad-market RISK_OFF block (never blocks SELL)
        if (
            self._strategy.market_regime.enabled
            and snapshot.market_regime is not None
            and not snapshot.market_regime.is_stale
            and snapshot.market_regime.regime == MarketRegimeState.RISK_OFF
        ):
            chg5 = snapshot.market_regime.regime_5m_change_pct
            chg5_str = f"{chg5:+.2f}%" if chg5 is not None else "n/a"
            reason = f"market_regime_risk_off(5m={chg5_str})"
            logger.info("[%s] Risk rejected: %s", symbol, reason)
            return RiskCheckResult(approved=False, reject_reason=reason)

        # Gate 2: Daily loss circuit breaker
        tripped, pnl_pct = self.is_circuit_breaker_tripped(
            daily_realized_pnl_krw=daily_realized_pnl_krw,
            daily_unrealized_pnl_krw=daily_unrealized_pnl_krw,
            total_equity_krw=total_equity_krw,
        )
        if tripped:
            reason = f"daily_loss_circuit_breaker({pnl_pct:.2f}%<={risk.daily_max_loss_pct:.2f}%)"
            logger.warning("[%s] Risk rejected: %s", symbol, reason)
            return RiskCheckResult(approved=False, reject_reason=reason)

        # Gate 2b: Max daily entries cap
        if risk.max_daily_trades > 0 and daily_trade_count >= risk.max_daily_trades:
            reason = f"max_daily_trades_reached({daily_trade_count}>={risk.max_daily_trades})"
            logger.info("[%s] Risk rejected: %s", symbol, reason)
            return RiskCheckResult(approved=False, reject_reason=reason)

        # Gate 3: KRX entry window (09:02 ~ 15:15) and blackout windows (e.g. 11:30-14:00)
        current_kst = now_kst or datetime.now(_KST).time()
        if not (risk.entry_start <= current_kst <= risk.entry_end):
            reason = (
                f"outside_entry_hours({current_kst.strftime('%H:%M')} not in "
                f"{risk.entry_start_time}~{risk.entry_end_time})"
            )
            logger.info("[%s] Risk rejected: %s", symbol, reason)
            return RiskCheckResult(approved=False, reject_reason=reason)

        blackout = risk.active_blackout_window(current_kst)
        if blackout is not None:
            reason = f"entry_blackout_window({blackout}, now={current_kst.strftime('%H:%M')})"
            logger.info("[%s] Risk rejected: %s", symbol, reason)
            return RiskCheckResult(approved=False, reject_reason=reason)

        # Gate 4: Duplicate holding / pending buy lock
        norm_pending = {normalize_symbol(s) for s in pending_buy_symbols}
        if symbol in open_positions or symbol in norm_pending:
            reason = "duplicate_position_or_pending_buy"
            logger.info("[%s] Risk rejected: %s", symbol, reason)
            return RiskCheckResult(approved=False, reject_reason=reason)

        # Gate 5: Max concurrent positions (open + pending buys)
        active_slots = len(open_positions) + len(norm_pending - set(open_positions.keys()))
        if active_slots >= risk.max_positions:
            reason = f"max_positions_reached({active_slots}>={risk.max_positions})"
            logger.info("[%s] Risk rejected: %s", symbol, reason)
            return RiskCheckResult(approved=False, reject_reason=reason)

        # Gate 6: Allocation clamping, KRX tick rounding, and >= 1 share sizing
        if available_cash_krw <= 0:
            return RiskCheckResult(approved=False, reject_reason="insufficient_available_cash")

        effective_alloc = min(decision.allocation_pct, risk.max_allocation_pct)
        if effective_alloc <= 0.0:
            return RiskCheckResult(approved=False, reject_reason="zero_allocation_pct")

        equity_base = total_equity_krw if total_equity_krw > 0 else available_cash_krw
        budget_krw = min(int(equity_base * effective_alloc), available_cash_krw)

        expected_price = snapshot.orderbook.best_ask or snapshot.price_context.last_price
        if expected_price <= 0:
            return RiskCheckResult(approved=False, reject_reason="invalid_reference_price")

        if decision.order_type == OrderType.LIMIT:
            raw_limit = decision.limit_price if decision.limit_price > 0 else expected_price
            limit_price = round_to_tick(raw_limit, mode="floor")
            sizing_price = limit_price
        else:
            limit_price = 0
            sizing_price = expected_price

        qty = budget_krw // sizing_price
        if qty < 1:
            reason = f"quantity_below_one_share(budget={budget_krw}, price={sizing_price})"
            logger.info("[%s] Risk rejected: %s", symbol, reason)
            return RiskCheckResult(approved=False, reject_reason=reason)

        order_amount = qty * sizing_price
        if order_amount < risk.min_order_amount_krw:
            reason = (
                f"below_min_order_amount({order_amount}<{risk.min_order_amount_krw})"
            )
            logger.info("[%s] Risk rejected: %s", symbol, reason)
            return RiskCheckResult(approved=False, reject_reason=reason)

        clamped_tp = self.clamp_take_profit_pct(decision.take_profit_pct)
        clamped_sl = self.clamp_stop_loss_pct(decision.stop_loss_pct)
        trailing = risk.trailing_stop_pct if risk.trailing_stop_enabled else None

        intent = OrderIntent(
            symbol=symbol,
            side=OrderSide.BUY,
            order_type=decision.order_type,
            quantity=qty,
            limit_price=limit_price,
            expected_price=expected_price,
            exchange=ExchangeType.KRX,
            take_profit_pct=clamped_tp,
            stop_loss_pct=clamped_sl,
            trailing_stop_pct=trailing,
            detection_source=snapshot.detection_source,
            decision_id=decision_id,
            reason=decision.reason,
        )
        return RiskCheckResult(approved=True, intent=intent)
