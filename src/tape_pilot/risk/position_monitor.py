"""Zero-latency tick-driven PositionMonitor (Hard TP / Hard SL / Trailing Stop / EOD / CLOSING lock)."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, time

from tape_pilot.config import StrategyConfig
from tape_pilot.models.decision import OrderType
from tape_pilot.models.market import ExchangeType, TradeTick
from tape_pilot.models.order import (
    CloseReason,
    OrderIntent,
    OrderSide,
    Position,
    PositionState,
)
from tape_pilot.models.symbol import normalize_symbol

logger = logging.getLogger(__name__)


class PositionMonitor:
    """Monitors active positions on every 0B tick with 0ms LLM-free exit enforcement.

    Safety invariants:
    - Clamps LLM TP/SL proposals into `strategy.risk` bounds upon registration.
    - Tracks `highest_price` per position; arms trailing stop once unrealized profit reaches
      `trailing_stop_activation_pct` (default +0.6%), then triggers on `trailing_stop_pct`
      (default 0.5%) drawdown from peak.
    - Enforces `OPEN -> CLOSING -> CLOSED` state transitions so concurrent exit triggers
      (HARD_TP / HARD_SL / TRAILING_STOP / LLM_SELL / EOD_CLOSE) can never fire duplicate sells.
    - Reverts `CLOSING -> OPEN` strictly on explicit cancel/reject recovery.
    - Emits MARKET exit intents so execution runs at Rate Limiter HIGH priority.
    """

    def __init__(self, strategy: StrategyConfig) -> None:
        self._strategy = strategy
        self._positions: dict[str, Position] = {}
        self._last_closed_at: dict[str, datetime] = {}

    @property
    def positions(self) -> dict[str, Position]:
        """Return shallow copy of tracked open/closing positions."""
        return dict(self._positions)

    @property
    def held_symbols(self) -> set[str]:
        """Return symbols currently in OPEN or CLOSING state (for WatchlistManager protection)."""
        return set(self._positions.keys())

    def get(self, symbol: str) -> Position | None:
        return self._positions.get(normalize_symbol(symbol))

    def get_last_closed_at(self, symbol: str) -> datetime | None:
        """Return timestamp when `symbol` was most recently closed, if any."""
        return self._last_closed_at.get(normalize_symbol(symbol))

    def record_external_close(self, symbol: str, *, closed_at: datetime | None = None) -> None:
        """Record a recent close timestamp even if the position was already removed."""
        norm = normalize_symbol(symbol)
        if norm:
            ts = closed_at or datetime.now(UTC)
            self._last_closed_at[norm] = ts if ts.tzinfo is not None else ts.replace(tzinfo=UTC)

    def is_recently_closed(
        self,
        symbol: str,
        *,
        now: datetime | None = None,
        grace_seconds: float = 5.0,
    ) -> bool:
        """Return True if `symbol` closed within `grace_seconds` (or `now` predates close)."""
        norm = normalize_symbol(symbol)
        closed_at = self._last_closed_at.get(norm)
        if closed_at is None:
            return False
        ref = now or datetime.now(UTC)
        if closed_at.tzinfo is None:
            closed_at = closed_at.replace(tzinfo=UTC)
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=UTC)
        return (ref - closed_at).total_seconds() < grace_seconds

    def _clamp_tp(self, proposed: float | None) -> float:
        risk = self._strategy.risk
        base = (
            proposed
            if proposed is not None and proposed > 0
            else self._strategy.active_preset.default_take_profit_pct
        )
        return round(min(risk.max_take_profit_pct, max(risk.min_take_profit_pct, base)), 4)

    def _clamp_sl(self, proposed: float | None) -> float:
        risk = self._strategy.risk
        base = (
            proposed
            if proposed is not None and proposed > 0
            else self._strategy.active_preset.default_stop_loss_pct
        )
        return round(min(risk.max_stop_loss_pct, max(risk.min_stop_loss_pct, base)), 4)

    def open_position(
        self,
        *,
        symbol: str,
        quantity: int,
        entry_avg_price: float,
        take_profit_pct: float | None = None,
        stop_loss_pct: float | None = None,
        detection_source: str = "",
        buy_fee_krw: float = 0.0,
        position_id: int | None = None,
        opened_at: datetime | None = None,
    ) -> Position:
        """Register a newly opened position or merge an additional partial buy fill."""
        norm = normalize_symbol(symbol)
        risk = self._strategy.risk
        existing = self._positions.get(norm)

        # Never clobber an active (OPEN or CLOSING) position with a duplicate OPEN entry
        if existing is not None and existing.state != PositionState.CLOSED:
            total_qty = existing.quantity + quantity
            weighted_avg = (
                (existing.entry_avg_price * existing.quantity) + (entry_avg_price * quantity)
            ) / total_qty
            existing.quantity = total_qty
            existing.entry_avg_price = round(weighted_avg, 4)
            existing.buy_fee_krw += buy_fee_krw
            existing.update_high_water_mark(entry_avg_price)
            return existing

        clamped_tp = self._clamp_tp(take_profit_pct)
        clamped_sl = self._clamp_sl(stop_loss_pct)
        trailing = risk.trailing_stop_pct if risk.trailing_stop_enabled else None

        pos = Position(
            position_id=position_id,
            symbol=norm,
            quantity=quantity,
            entry_avg_price=entry_avg_price,
            take_profit_pct=clamped_tp,
            stop_loss_pct=clamped_sl,
            trailing_stop_pct=trailing,
            trailing_activation_pct=risk.trailing_stop_activation_pct,
            trailing_min_profit_pct=risk.trailing_min_profit_pct,
            trailing_activated=False,
            high_water_mark=entry_avg_price,
            state=PositionState.OPEN,
            detection_source=detection_source,
            buy_fee_krw=buy_fee_krw,
            opened_at=opened_at or datetime.now(UTC),
        )
        self._positions[norm] = pos
        self._last_closed_at.pop(norm, None)
        return pos

    def sync_from_balance(
        self,
        *,
        symbol: str,
        quantity: int,
        avg_entry_price: float,
        current_price: float = 0.0,
        detection_source: str = "startup_sync",
        allow_create: bool = True,
    ) -> Position | None:
        """Synchronize position state from broker kt00018 startup or WS 04 balance event."""
        norm = normalize_symbol(symbol)
        if quantity <= 0:
            self._positions.pop(norm, None)
            return None

        existing = self._positions.get(norm)
        if existing is None:
            if not allow_create:
                return None
            pos = self.open_position(
                symbol=norm,
                quantity=quantity,
                entry_avg_price=avg_entry_price,
                detection_source=detection_source,
            )
            if current_price > 0:
                pos.update_high_water_mark(current_price)
            return pos

        if existing.state != PositionState.OPEN:
            return existing

        existing.quantity = quantity
        if avg_entry_price > 0:
            existing.entry_avg_price = avg_entry_price
        if current_price > 0:
            existing.update_high_water_mark(current_price)
        return existing

    def request_close(
        self,
        symbol: str,
        *,
        expected_price: int,
        close_reason: CloseReason,
        order_type: OrderType = OrderType.MARKET,
        limit_price: int = 0,
        decision_id: int | None = None,
        reason: str = "",
    ) -> OrderIntent | None:
        """Atomically transition OPEN -> CLOSING and emit a sell OrderIntent.

        Returns None if the position does not exist or is already CLOSING/CLOSED.
        """
        norm = normalize_symbol(symbol)
        pos = self._positions.get(norm)
        if pos is None or pos.state != PositionState.OPEN:
            return None

        pos.state = PositionState.CLOSING
        pos.exit_reason = close_reason
        return OrderIntent(
            symbol=norm,
            side=OrderSide.SELL,
            order_type=order_type,
            quantity=pos.quantity,
            limit_price=limit_price if order_type == OrderType.LIMIT else 0,
            expected_price=max(1, expected_price),
            exchange=ExchangeType.KRX,
            detection_source=pos.detection_source,
            decision_id=decision_id,
            close_reason=close_reason,
            reason=reason or close_reason.value,
        )

    def revert_closing(self, symbol: str) -> bool:
        """Revert CLOSING -> OPEN if a sell order was cancelled or rejected before filling."""
        norm = normalize_symbol(symbol)
        pos = self._positions.get(norm)
        if pos is None or pos.state != PositionState.CLOSING:
            return False
        pos.state = PositionState.OPEN
        pos.exit_reason = None
        logger.warning("[%s] Reverted position state CLOSING -> OPEN after sell cancel/reject", norm)
        return True

    def reduce_position_on_partial_sell(self, symbol: str, sold_qty: int) -> Position | None:
        """Decrement remaining quantity on a partial sell fill while keeping CLOSING lock."""
        norm = normalize_symbol(symbol)
        pos = self._positions.get(norm)
        if pos is None or sold_qty <= 0:
            return pos
        remaining = pos.quantity - sold_qty
        if remaining > 0:
            pos.quantity = remaining
            return pos
        return pos

    def apply_sell_fill(
        self,
        symbol: str,
        *,
        exec_qty: int,
        exec_price: float,
        exit_reason: CloseReason | None = None,
        sell_fee_krw: float = 0.0,
        sell_tax_krw: float = 0.0,
        closed_at: datetime | None = None,
    ) -> Position | None:
        """Apply an incremental sell fill and close the position ONLY when remaining_qty reaches 0.

        While `remaining_qty > 0`, the position remains in `CLOSING` with decremented `quantity`,
        returning `None` so split fills are never double-counted as separate completed trades.
        Once `remaining_qty == 0`, closes the position once using the weighted-average exit price
        and cumulative sell fees/taxes across all partial fills.
        """
        norm = normalize_symbol(symbol)
        pos = self._positions.get(norm)
        if pos is None or exec_qty <= 0:
            return None

        applied_qty = min(exec_qty, pos.quantity)
        pos.closed_quantity += applied_qty
        pos.closed_value_krw += float(exec_price) * applied_qty
        pos.sell_fee_krw = round(pos.sell_fee_krw + sell_fee_krw, 2)
        pos.sell_tax_krw = round(pos.sell_tax_krw + sell_tax_krw, 2)
        if exit_reason is not None and pos.exit_reason is None:
            pos.exit_reason = exit_reason

        remaining_qty = pos.quantity - applied_qty
        if remaining_qty > 0:
            pos.quantity = remaining_qty
            pos.state = PositionState.CLOSING
            return None

        total_sold_qty = pos.closed_quantity
        weighted_exit_price = (
            round(pos.closed_value_krw / total_sold_qty, 4)
            if total_sold_qty > 0
            else float(exec_price)
        )
        pos.quantity = total_sold_qty
        return self.mark_closed(
            norm,
            exit_price=weighted_exit_price,
            exit_reason=exit_reason or pos.exit_reason,
            sell_fee_krw=pos.sell_fee_krw,
            sell_tax_krw=pos.sell_tax_krw,
            closed_at=closed_at,
        )

    def mark_closed(
        self,
        symbol: str,
        *,
        exit_price: float,
        exit_reason: CloseReason | None = None,
        sell_fee_krw: float = 0.0,
        sell_tax_krw: float = 0.0,
        closed_at: datetime | None = None,
    ) -> Position | None:
        """Transition position to CLOSED, compute net realized PnL, and remove from active map."""
        norm = normalize_symbol(symbol)
        pos = self._positions.pop(norm, None)
        if pos is None:
            return None

        resolved_reason = exit_reason or pos.exit_reason or CloseReason.MANUAL
        gross_pnl = (exit_price - pos.entry_avg_price) * pos.quantity
        net_pnl = gross_pnl - pos.buy_fee_krw - sell_fee_krw - sell_tax_krw
        cost_basis = pos.entry_avg_price * pos.quantity
        pnl_pct = (net_pnl / cost_basis) * 100.0 if cost_basis > 0 else 0.0

        pos.state = PositionState.CLOSED
        pos.exit_price = exit_price
        pos.exit_reason = resolved_reason
        pos.realized_pnl_krw = round(net_pnl, 2)
        pos.realized_pnl_pct = round(pnl_pct, 4)
        pos.closed_at = closed_at or datetime.now(UTC)
        self._last_closed_at[norm] = (
            pos.closed_at if pos.closed_at.tzinfo is not None else pos.closed_at.replace(tzinfo=UTC)
        )
        return pos

    def on_tick(
        self,
        tick: TradeTick,
        *,
        now_kst: time | None = None,
    ) -> OrderIntent | None:
        """Evaluate a 0B tick synchronously (0ms) for EOD, Hard SL, Hard TP, or Trailing Stop."""
        norm = normalize_symbol(tick.symbol)
        pos = self._positions.get(norm)
        if pos is None or pos.state != PositionState.OPEN:
            return None

        price = float(tick.price)
        pos.update_high_water_mark(price)

        # 1. EOD forced liquidation (15:18 KST)
        if now_kst is not None and now_kst >= self._strategy.risk.force_close:
            logger.info("[%s] EOD_CLOSE triggered at %s", norm, now_kst.strftime("%H:%M"))
            return self.request_close(
                norm,
                expected_price=tick.price,
                close_reason=CloseReason.EOD_CLOSE,
                order_type=OrderType.MARKET,
                reason=f"EOD forced close at {now_kst.strftime('%H:%M')}",
            )

        pnl_pct = pos.unrealized_pnl_pct(price)

        # 2. Hard Stop Loss
        if pnl_pct <= -pos.stop_loss_pct:
            logger.info(
                "[%s] HARD_SL triggered (pnl=%.2f%% <= -%.2f%%)",
                norm,
                pnl_pct,
                pos.stop_loss_pct,
            )
            return self.request_close(
                norm,
                expected_price=tick.price,
                close_reason=CloseReason.HARD_SL,
                order_type=OrderType.MARKET,
                reason=f"Hard SL hit ({pnl_pct:.2f}% <= -{pos.stop_loss_pct:.2f}%)",
            )

        # 3. Hard Take Profit
        if pnl_pct >= pos.take_profit_pct:
            logger.info(
                "[%s] HARD_TP triggered (pnl=%.2f%% >= +%.2f%%)",
                norm,
                pnl_pct,
                pos.take_profit_pct,
            )
            return self.request_close(
                norm,
                expected_price=tick.price,
                close_reason=CloseReason.HARD_TP,
                order_type=OrderType.MARKET,
                reason=f"Hard TP hit (+{pnl_pct:.2f}% >= +{pos.take_profit_pct:.2f}%)",
            )

        # 4. Trailing Stop (active only after peak profit >= activation_pct, with min-profit floor)
        if pos.trailing_activated and pos.trailing_stop_pct is not None:
            peak_stop_price = pos.high_water_mark * (1.0 - (pos.trailing_stop_pct / 100.0))
            floor_stop_price = (
                pos.entry_avg_price * (1.0 + (pos.trailing_min_profit_pct / 100.0))
                if 0.0 < pos.trailing_min_profit_pct < pos.trailing_activation_pct
                else 0.0
            )
            effective_stop_price = max(peak_stop_price, floor_stop_price)
            drawdown_pct = pos.drawdown_from_peak_pct(price)
            if price <= effective_stop_price + 1e-9:
                hit_floor = floor_stop_price > peak_stop_price and floor_stop_price > 0.0
                logger.info(
                    "[%s] TRAILING_STOP triggered (peak=%.0f, cur=%d, pnl=%+.2f%%, dd=%.2f%%, stop_px=%.1f, floor=%s)",
                    norm,
                    pos.high_water_mark,
                    tick.price,
                    pnl_pct,
                    drawdown_pct,
                    effective_stop_price,
                    hit_floor,
                )
                return self.request_close(
                    norm,
                    expected_price=tick.price,
                    close_reason=CloseReason.TRAILING_STOP,
                    order_type=OrderType.MARKET,
                    reason=(
                        f"Trailing min-profit floor hit (pnl={pnl_pct:+.2f}% <= +{pos.trailing_min_profit_pct:.2f}%)"
                        if hit_floor
                        else (
                            f"Trailing stop hit (peak={pos.high_water_mark:.0f}, "
                            f"dd=-{drawdown_pct:.2f}%, pnl={pnl_pct:+.2f}%)"
                        )
                    ),
                )

        return None

    def check_eod_force_close(
        self,
        *,
        now_kst: time,
        latest_prices: dict[str, int] | None = None,
    ) -> list[OrderIntent]:
        """At or after 15:18 KST, emit MARKET EOD_CLOSE intents for all OPEN positions."""
        if now_kst < self._strategy.risk.force_close:
            return []

        prices = latest_prices or {}
        intents: list[OrderIntent] = []
        for sym, pos in list(self._positions.items()):
            if pos.state != PositionState.OPEN:
                continue
            ref_price = prices.get(sym) or int(round(pos.entry_avg_price))
            intent = self.request_close(
                sym,
                expected_price=max(1, ref_price),
                close_reason=CloseReason.EOD_CLOSE,
                order_type=OrderType.MARKET,
                reason=f"EOD forced liquidation at {now_kst.strftime('%H:%M')}",
            )
            if intent is not None:
                intents.append(intent)
        return intents
