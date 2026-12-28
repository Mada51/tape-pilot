"""Offline ReplayPaperBroker simulating KRX fills against live 0D orderbooks with fees, taxes, and slippage."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from tape_pilot.config import StrategyConfig
from tape_pilot.execution.broker import BaseBroker, FillCallback, PositionClosedCallback
from tape_pilot.models.decision import OrderType
from tape_pilot.models.market import ExchangeType, OrderbookSnapshot, TradeTick
from tape_pilot.models.order import (
    AccountSummary,
    FillEvent,
    OrderIntent,
    OrderRecord,
    OrderSide,
    OrderStatus,
    Position,
    compute_slippage_bps,
)
from tape_pilot.models.symbol import normalize_symbol
from tape_pilot.risk.position_monitor import PositionMonitor


class ReplayPaperBroker(BaseBroker):
    """Orderbook-aware simulated KRX broker for BOT_MODE=replay and deterministic E2E tests.

    Fill rules:
    - MARKET BUY  -> fills immediately at best_ask (fallback: last_price / expected_price)
    - MARKET SELL -> fills immediately at best_bid (fallback: last_price / expected_price)
    - LIMIT BUY   -> fills at min(limit_price, best_ask) when best_ask <= limit_price
    - LIMIT SELL  -> fills at max(limit_price, best_bid) when best_bid >= limit_price
    """

    def __init__(
        self,
        *,
        strategy: StrategyConfig,
        position_monitor: PositionMonitor,
        initial_cash_krw: int | None = None,
    ) -> None:
        self._strategy = strategy
        self._position_monitor = position_monitor
        self._cash_krw: float = float(
            initial_cash_krw
            if initial_cash_krw is not None
            else strategy.execution.initial_paper_cash_krw
        )
        self._initial_cash_krw = self._cash_krw
        self._daily_realized_pnl_krw = 0.0

        self._orderbooks: dict[str, OrderbookSnapshot] = {}
        self._last_prices: dict[str, int] = {}
        self._orders: dict[str, OrderRecord] = {}
        self._resting_limit_orders: dict[str, OrderRecord] = {}
        self._fill_callbacks: list[FillCallback] = []
        self._closed_callbacks: list[PositionClosedCallback] = []
        self._fill_history: list[FillEvent] = []

    @property
    def cash_krw(self) -> int:
        return max(0, int(round(self._cash_krw)))

    @property
    def daily_realized_pnl_krw(self) -> float:
        return self._daily_realized_pnl_krw

    def set_daily_realized_pnl(self, realized_pnl_krw: float) -> None:
        """Restore today's KST cumulative realized PnL (e.g. from SQLite on mid-day restart)."""
        self._daily_realized_pnl_krw = round(float(realized_pnl_krw), 2)

    def reset_daily_pnl(self) -> None:
        """Reset intraday realized PnL counter at KST midnight rollover."""
        self._daily_realized_pnl_krw = 0.0

    @property
    def total_equity_krw(self) -> int:
        holdings_val = 0.0
        for sym, pos in self._position_monitor.positions.items():
            px = self._last_prices.get(sym) or int(round(pos.entry_avg_price))
            holdings_val += px * pos.quantity
        return max(0, int(round(self._cash_krw + holdings_val)))

    @property
    def fill_history(self) -> list[FillEvent]:
        return list(self._fill_history)

    @property
    def pending_buy_symbols(self) -> set[str]:
        return {
            o.symbol
            for o in self._resting_limit_orders.values()
            if o.side == OrderSide.BUY and o.status == OrderStatus.SUBMITTED
        }

    @property
    def pending_sell_symbols(self) -> set[str]:
        return {
            o.symbol
            for o in self._resting_limit_orders.values()
            if o.side == OrderSide.SELL and o.status == OrderStatus.SUBMITTED
        }

    def get_positions(self) -> dict[str, Position]:
        return self._position_monitor.positions

    def on_fill(self, handler: FillCallback) -> None:
        self._fill_callbacks.append(handler)

    def on_position_closed(self, handler: PositionClosedCallback) -> None:
        self._closed_callbacks.append(handler)

    async def get_account_summary(self) -> AccountSummary:
        cash = self.cash_krw
        return AccountSummary(
            deposit_krw=cash,
            orderable_cash_krw=cash,
            d1_deposit_krw=cash,
            d2_deposit_krw=cash,
        )

    async def reconcile_on_startup(self) -> tuple[AccountSummary, dict[str, Position]]:
        return await self.get_account_summary(), self._position_monitor.positions

    async def update_orderbook(self, orderbook: OrderbookSnapshot) -> list[FillEvent]:
        """Update latest 0D book for a symbol and match any resting LIMIT orders."""
        sym = normalize_symbol(orderbook.symbol)
        self._orderbooks[sym] = orderbook
        if orderbook.best_bid:
            self._last_prices.setdefault(sym, orderbook.best_bid)
        return await self._match_resting_orders(sym, now=orderbook.timestamp)

    async def update_trade(self, tick: TradeTick) -> list[FillEvent]:
        """Update latest 0B trade price and match any resting LIMIT orders crossing price."""
        sym = normalize_symbol(tick.symbol)
        self._last_prices[sym] = tick.price
        return await self._match_resting_orders(sym, now=tick.timestamp, trade_price=tick.price)

    async def submit_order(
        self,
        intent: OrderIntent,
        *,
        now: datetime | None = None,
    ) -> OrderRecord:
        """Submit and immediately match (or rest if unfilled LIMIT) a simulated KRX order."""
        ts = now or datetime.now(UTC)
        sym = normalize_symbol(intent.symbol)
        if intent.side == OrderSide.SELL and sym in self.pending_sell_symbols:
            raise ValueError(
                f"[{sym}] Duplicate SELL rejected while resting sell order is already active"
            )
        if intent.side == OrderSide.SELL and sym in self.pending_buy_symbols:
            raise ValueError(
                f"[{sym}] Early SELL rejected while resting buy order is still in progress"
            )
        order_id = f"sim_{uuid.uuid4().hex[:10]}"
        broker_no = f"PAPER-{uuid.uuid4().hex[:8].upper()}"

        record = OrderRecord(
            order_id=order_id,
            kiwoom_ord_no=broker_no,
            decision_id=intent.decision_id,
            symbol=sym,
            side=intent.side,
            order_type=intent.order_type,
            req_price=intent.limit_price if intent.order_type == OrderType.LIMIT else 0,
            req_qty=intent.quantity,
            expected_price=intent.expected_price,
            status=OrderStatus.SUBMITTED,
            exchange=ExchangeType.KRX,
            detection_source=intent.detection_source,
            take_profit_pct=intent.take_profit_pct,
            stop_loss_pct=intent.stop_loss_pct,
            close_reason=intent.close_reason,
            created_at=ts,
            updated_at=ts,
        )
        self._orders[order_id] = record

        fill_price = self._resolve_immediate_fill_price(record)
        if fill_price is not None:
            await self._execute_fill(record, fill_price=fill_price, ts=ts)
        else:
            self._resting_limit_orders[order_id] = record

        return record

    async def amend_order(
        self,
        order_id: str,
        *,
        new_price: int,
        new_qty: int | None = None,
    ) -> OrderRecord:
        record = self._resting_limit_orders.get(order_id) or self._orders.get(order_id)
        if record is None:
            raise ValueError(f"Simulated order {order_id!r} not found")
        record.req_price = new_price
        if new_qty is not None:
            record.req_qty = new_qty
        record.updated_at = datetime.now(UTC)
        fill_price = self._resolve_immediate_fill_price(record)
        if fill_price is not None and order_id in self._resting_limit_orders:
            self._resting_limit_orders.pop(order_id, None)
            await self._execute_fill(record, fill_price=fill_price, ts=record.updated_at)
        return record

    async def cancel_order(self, order_id: str) -> OrderRecord:
        record = self._orders.get(order_id)
        if record is None:
            raise ValueError(f"Simulated order {order_id!r} not found")
        self._resting_limit_orders.pop(order_id, None)
        if record.status in (OrderStatus.PENDING, OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED):
            record.status = OrderStatus.CANCELLED
            record.updated_at = datetime.now(UTC)
            if record.side == OrderSide.SELL and record.filled_qty == 0:
                self._position_monitor.revert_closing(record.symbol)
        return record

    def _resolve_immediate_fill_price(
        self,
        record: OrderRecord,
        *,
        trade_price: int | None = None,
    ) -> int | None:
        ob = self._orderbooks.get(record.symbol)
        last_px = trade_price or self._last_prices.get(record.symbol)

        if record.order_type == OrderType.MARKET:
            if record.side == OrderSide.BUY:
                return (ob.best_ask if ob and ob.best_ask else None) or last_px or record.expected_price
            return (ob.best_bid if ob and ob.best_bid else None) or last_px or record.expected_price

        # LIMIT order matching
        limit_px = record.req_price
        if record.side == OrderSide.BUY:
            market_ask = ob.best_ask if ob and ob.best_ask else None
            if market_ask is not None and market_ask <= limit_px:
                return min(limit_px, market_ask)
            if trade_price is not None and trade_price <= limit_px:
                return min(limit_px, trade_price)
            return None

        market_bid = ob.best_bid if ob and ob.best_bid else None
        if market_bid is not None and market_bid >= limit_px:
            return max(limit_px, market_bid)
        if trade_price is not None and trade_price >= limit_px:
            return max(limit_px, trade_price)
        return None

    async def _match_resting_orders(
        self,
        symbol: str,
        *,
        now: datetime,
        trade_price: int | None = None,
    ) -> list[FillEvent]:
        filled: list[FillEvent] = []
        for order_id, record in list(self._resting_limit_orders.items()):
            if record.symbol != symbol:
                continue
            fill_price = self._resolve_immediate_fill_price(record, trade_price=trade_price)
            if fill_price is not None:
                self._resting_limit_orders.pop(order_id, None)
                ev = await self._execute_fill(record, fill_price=fill_price, ts=now)
                filled.append(ev)
        return filled

    async def _execute_fill(
        self,
        record: OrderRecord,
        *,
        fill_price: int,
        ts: datetime,
    ) -> FillEvent:
        exec_cfg = self._strategy.execution
        qty = record.req_qty
        notional = fill_price * qty
        fee_rate = exec_cfg.buy_fee_rate if record.side == OrderSide.BUY else exec_cfg.sell_fee_rate
        fee_krw = round(notional * fee_rate, 2)
        tax_krw = round(notional * exec_cfg.sell_tax_rate, 2) if record.side == OrderSide.SELL else 0.0
        slippage_bps = compute_slippage_bps(record.side, record.expected_price, fill_price)

        record.filled_qty = qty
        record.avg_fill_price = float(fill_price)
        record.status = OrderStatus.FILLED
        record.updated_at = ts

        fill_event = FillEvent(
            kiwoom_ord_no=record.kiwoom_ord_no or record.order_id,
            order_id=record.order_id,
            symbol=record.symbol,
            side=record.side,
            status="체결",
            order_qty=qty,
            order_price=record.req_price or fill_price,
            unfilled_qty=0,
            exec_price=fill_price,
            exec_qty=qty,
            expected_price=record.expected_price,
            slippage_bps=slippage_bps,
            fee_krw=fee_krw,
            tax_krw=tax_krw,
            timestamp=ts,
        )
        self._fill_history.append(fill_event)

        closed_pos: Position | None = None
        if record.side == OrderSide.BUY:
            self._cash_krw -= notional + fee_krw
            self._position_monitor.open_position(
                symbol=record.symbol,
                quantity=qty,
                entry_avg_price=float(fill_price),
                take_profit_pct=record.take_profit_pct,
                stop_loss_pct=record.stop_loss_pct,
                detection_source=record.detection_source,
                buy_fee_krw=fee_krw,
                opened_at=ts,
            )
        else:
            self._cash_krw += notional - fee_krw - tax_krw
            closed_pos = self._position_monitor.mark_closed(
                record.symbol,
                exit_price=float(fill_price),
                exit_reason=record.close_reason,
                sell_fee_krw=fee_krw,
                sell_tax_krw=tax_krw,
                closed_at=ts,
            )
            if closed_pos is not None and closed_pos.realized_pnl_krw is not None:
                self._daily_realized_pnl_krw = round(
                    self._daily_realized_pnl_krw + closed_pos.realized_pnl_krw, 2
                )

        for cb in self._fill_callbacks:
            await cb(record, fill_event)
        if closed_pos is not None:
            for ccb in self._closed_callbacks:
                await ccb(closed_pos)

        return fill_event
