"""Kiwoom KRX broker executor with unfilled LIMIT timeout cancel, WS 00/04 sync, and startup reconciliation."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import UTC, datetime
from typing import Any

from tape_pilot.config import StrategyConfig, is_real_kiwoom_url
from tape_pilot.execution.broker import BaseBroker, FillCallback, PositionClosedCallback
from tape_pilot.kiwoom.exceptions import (
    KiwoomOrderError,
    ReadOnlyClientError,
    UnsupportedExchangeError,
)
from tape_pilot.kiwoom.rest_client import KiwoomRESTClient
from tape_pilot.kiwoom.schemas import (
    parse_padded_float,
    parse_padded_int,
    parse_signed_price,
)
from tape_pilot.kiwoom.ws_client import KiwoomWSClient
from tape_pilot.models.decision import OrderType
from tape_pilot.models.market import ExchangeType
from tape_pilot.models.order import (
    AccountSummary,
    BalanceEvent,
    FillEvent,
    OrderIntent,
    OrderRecord,
    OrderSide,
    OrderStatus,
    Position,
    PositionState,
    compute_slippage_bps,
)
from tape_pilot.models.symbol import normalize_symbol
from tape_pilot.risk.position_monitor import PositionMonitor

logger = logging.getLogger(__name__)

_ACTIVE_ORDER_STATUSES = frozenset({
    OrderStatus.PENDING,
    OrderStatus.SUBMITTED,
    OrderStatus.PARTIALLY_FILLED,
})


def _extract_holdings_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("acnt_evlt_remn_indv_tot", "output", "output1", "data", "holdings"):
        val = payload.get(key)
        if isinstance(val, list):
            return [row for row in val if isinstance(row, dict)]
    for val in payload.values():
        if isinstance(val, list) and val and isinstance(val[0], dict):
            return val
    return []


class KiwoomBroker(BaseBroker):
    """KRX-only Kiwoom broker syncing REST orders (kt10000~kt10003) with WS 00/04 streams."""

    def __init__(
        self,
        *,
        strategy: StrategyConfig,
        rest_client: KiwoomRESTClient,
        position_monitor: PositionMonitor,
        ws_client: KiwoomWSClient | None = None,
        allow_live_url: bool = False,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        balance_post_close_grace_seconds: float = 5.0,
    ) -> None:
        # Fail-fast safety barrier: never attach order broker to read-only client or live api.kiwoom.com in non-live mode
        if getattr(rest_client, "read_only", False):
            raise ReadOnlyClientError(
                "KiwoomBroker cannot use a read_only=True KiwoomRESTClient for order execution"
            )
        rest_url = str(getattr(rest_client, "base_url", "") or "")
        if not allow_live_url and rest_url and is_real_kiwoom_url(rest_url):
            raise KiwoomOrderError(
                f"Fail-fast safety block: KiwoomBroker refused live URL {rest_url!r} "
                "(only permitted when BOT_MODE=live with CONFIRM_LIVE_TRADING=YES)"
            )
        if ws_client is not None:
            if getattr(ws_client, "read_only", False):
                raise ReadOnlyClientError(
                    "KiwoomBroker cannot use a read_only=True KiwoomWSClient for order streams"
                )
            ws_url = str(getattr(ws_client, "ws_url", "") or "")
            if not allow_live_url and ws_url and is_real_kiwoom_url(ws_url):
                raise KiwoomOrderError(
                    f"Fail-fast safety block: KiwoomBroker refused live WS URL {ws_url!r} "
                    "(only permitted when BOT_MODE=live with CONFIRM_LIVE_TRADING=YES)"
                )

        self._strategy = strategy
        self._rest = rest_client
        self._ws = ws_client
        self._position_monitor = position_monitor
        self._sleep = sleep_fn
        self._balance_post_close_grace_seconds = max(0.0, float(balance_post_close_grace_seconds))

        self._orders: dict[str, OrderRecord] = {}
        self._broker_to_internal: dict[str, str] = {}
        self._order_costs: dict[str, tuple[float, float]] = {}  # order_id -> (cum_fee, cum_tax)
        self._timeout_tasks: dict[str, asyncio.Task[None]] = {}
        self._fill_callbacks: list[FillCallback] = []
        self._closed_callbacks: list[PositionClosedCallback] = []
        self._last_account_summary = AccountSummary()
        self._daily_realized_pnl_krw = 0.0

        if self._ws is not None:
            self._ws.on_fill(self.handle_fill_event)
            self._ws.on_balance(self.handle_balance_event)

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
    def last_account_summary(self) -> AccountSummary:
        return self._last_account_summary

    @property
    def pending_buy_symbols(self) -> set[str]:
        return {
            o.symbol
            for o in self._orders.values()
            if o.side == OrderSide.BUY and o.status in _ACTIVE_ORDER_STATUSES
        }

    @property
    def pending_sell_symbols(self) -> set[str]:
        return {
            o.symbol
            for o in self._orders.values()
            if o.side == OrderSide.SELL and o.status in _ACTIVE_ORDER_STATUSES
        }

    def get_order(self, order_id: str) -> OrderRecord | None:
        return self._orders.get(order_id)

    def get_positions(self) -> dict[str, Position]:
        return self._position_monitor.positions

    def on_fill(self, handler: FillCallback) -> None:
        self._fill_callbacks.append(handler)

    def on_position_closed(self, handler: PositionClosedCallback) -> None:
        self._closed_callbacks.append(handler)

    async def get_account_summary(self) -> AccountSummary:
        summary = await self._rest.get_account_summary()
        self._last_account_summary = summary
        return summary

    async def reconcile_on_startup(self) -> tuple[AccountSummary, dict[str, Position]]:
        """Sync available cash (kt00001) and pre-existing holdings (kt00018) on startup."""
        summary = await self.get_account_summary()
        holdings_raw = await self._rest.get_account_holdings()
        rows = _extract_holdings_rows(holdings_raw)

        for row in rows:
            raw_code = str(row.get("stk_cd") or row.get("code") or row.get("pdno") or "")
            symbol = normalize_symbol(raw_code)
            if not symbol or len(symbol) < 6:
                continue
            qty = parse_padded_int(
                row.get("rmnd_qty", row.get("hldg_qty", row.get("qty", 0))),
                absolute=True,
            )
            if qty <= 0:
                continue
            avg_price = float(
                parse_padded_float(
                    row.get("pur_pric", row.get("pchs_avg_pric", row.get("avg_price", 0))),
                    default=0.0,
                    absolute=True,
                )
                or 0.0
            )
            cur_price = parse_signed_price(row.get("cur_prc", row.get("prpr", 0)))
            if avg_price <= 0 and cur_price > 0:
                avg_price = float(cur_price)
            if avg_price > 0:
                self._position_monitor.sync_from_balance(
                    symbol=symbol,
                    quantity=qty,
                    avg_entry_price=avg_price,
                    current_price=float(cur_price),
                    detection_source="startup_kt00018",
                )

        logger.info(
            "Startup reconcile complete: orderable_cash=%d KRW, open_positions=%s",
            summary.orderable_cash_krw,
            sorted(self._position_monitor.positions.keys()),
        )
        return summary, self._position_monitor.positions

    async def submit_order(self, intent: OrderIntent) -> OrderRecord:
        """Submit a KRX buy (kt10000) or sell (kt10001) order; market orders send ord_uv=''."""
        if intent.exchange != ExchangeType.KRX:
            raise UnsupportedExchangeError(
                f"KiwoomBroker requires KRX exchange only, got {intent.exchange}"
            )

        norm_sym = normalize_symbol(intent.symbol)
        if intent.side == OrderSide.SELL and norm_sym in self.pending_sell_symbols:
            raise KiwoomOrderError(
                f"[{norm_sym}] Duplicate SELL rejected while pending sell order is already active"
            )
        if intent.side == OrderSide.SELL and norm_sym in self.pending_buy_symbols:
            raise KiwoomOrderError(
                f"[{norm_sym}] Early SELL rejected while BUY order is still in progress"
            )

        now = datetime.now(UTC)
        order_id = f"ord_{uuid.uuid4().hex[:12]}"
        req_price = intent.limit_price if intent.order_type == OrderType.LIMIT else 0
        record = OrderRecord(
            order_id=order_id,
            decision_id=intent.decision_id,
            symbol=norm_sym,
            side=intent.side,
            order_type=intent.order_type,
            req_price=req_price,
            req_qty=intent.quantity,
            expected_price=intent.expected_price,
            status=OrderStatus.PENDING,
            exchange=ExchangeType.KRX,
            detection_source=intent.detection_source,
            take_profit_pct=intent.take_profit_pct,
            stop_loss_pct=intent.stop_loss_pct,
            close_reason=intent.close_reason,
            created_at=now,
            updated_at=now,
        )
        self._orders[order_id] = record
        self._order_costs[order_id] = (0.0, 0.0)

        try:
            if intent.side == OrderSide.BUY:
                resp = await self._rest.place_buy_order(
                    symbol=record.symbol,
                    quantity=record.req_qty,
                    order_type=record.order_type,
                    price=req_price,
                    exchange=ExchangeType.KRX,
                )
            else:
                resp = await self._rest.place_sell_order(
                    symbol=record.symbol,
                    quantity=record.req_qty,
                    order_type=record.order_type,
                    price=req_price,
                    exchange=ExchangeType.KRX,
                )
        except Exception:
            record.status = OrderStatus.REJECTED
            record.updated_at = datetime.now(UTC)
            if record.side == OrderSide.SELL and record.symbol not in self.pending_sell_symbols:
                self._position_monitor.revert_closing(record.symbol)
            raise

        record.kiwoom_ord_no = resp.order_no
        record.status = OrderStatus.SUBMITTED
        record.updated_at = datetime.now(UTC)
        if resp.order_no:
            self._broker_to_internal[resp.order_no] = order_id

        # Schedule automatic kt10003 cancellation for unfilled LIMIT orders
        if record.order_type == OrderType.LIMIT:
            timeout_sec = float(self._strategy.risk.unfilled_order_timeout_seconds)
            self._timeout_tasks[order_id] = asyncio.create_task(
                self._cancel_if_unfilled_after(order_id, timeout_sec)
            )

        return record

    async def amend_order(
        self,
        order_id: str,
        *,
        new_price: int,
        new_qty: int | None = None,
    ) -> OrderRecord:
        """Amend an active order via kt10002."""
        record = self._orders.get(order_id)
        if record is None or not record.kiwoom_ord_no:
            raise ValueError(f"Order {order_id!r} not found or missing broker order_no")

        qty = new_qty if new_qty is not None else max(1, record.req_qty - record.filled_qty)
        resp = await self._rest.amend_order(
            orig_order_no=record.kiwoom_ord_no,
            symbol=record.symbol,
            quantity=qty,
            price=new_price,
            exchange=ExchangeType.KRX,
        )
        if resp.order_no:
            record.kiwoom_ord_no = resp.order_no
            self._broker_to_internal[resp.order_no] = order_id
        record.req_price = new_price
        record.updated_at = datetime.now(UTC)
        return record

    async def cancel_order(self, order_id: str) -> OrderRecord:
        """Cancel an unfilled or partially-filled order via kt10003."""
        record = self._orders.get(order_id)
        if record is None:
            raise ValueError(f"Order {order_id!r} not found")
        if record.status not in _ACTIVE_ORDER_STATUSES:
            return record

        self._cancel_timeout_task(order_id)
        if record.kiwoom_ord_no:
            await self._rest.cancel_order(
                orig_order_no=record.kiwoom_ord_no,
                symbol=record.symbol,
                quantity=0,  # cancel remaining unfilled quantity
                exchange=ExchangeType.KRX,
            )

        record.status = OrderStatus.CANCELLED
        record.updated_at = datetime.now(UTC)
        if (
            record.side == OrderSide.SELL
            and record.filled_qty < record.req_qty
            and record.symbol not in self.pending_sell_symbols
        ):
            # PositionMonitor.apply_sell_fill already decremented remaining quantity on any partial fills
            self._position_monitor.revert_closing(record.symbol)
        return record

    async def _cancel_if_unfilled_after(self, order_id: str, timeout_seconds: float) -> None:
        try:
            await self._sleep(timeout_seconds)
            record = self._orders.get(order_id)
            if record is None or record.status not in _ACTIVE_ORDER_STATUSES:
                return
            logger.info(
                "[%s] LIMIT order %s unfilled after %.1fs; auto-cancelling via kt10003",
                record.symbol,
                order_id,
                timeout_seconds,
            )
            await self.cancel_order(order_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Error during unfilled LIMIT order timeout cancel for %s", order_id)
        finally:
            self._timeout_tasks.pop(order_id, None)

    def _cancel_timeout_task(self, order_id: str) -> None:
        task = self._timeout_tasks.pop(order_id, None)
        if task is not None and not task.done():
            task.cancel()

    async def handle_fill_event(self, fill: FillEvent) -> None:
        """Synchronize WS `00` (주문체결통보) partial/full fills, cancellations, and positions."""
        symbol = normalize_symbol(fill.symbol)
        order_id = self._broker_to_internal.get(fill.kiwoom_ord_no) or (
            self._broker_to_internal.get(fill.orig_ord_no) if fill.orig_ord_no else None
        )
        record = self._orders.get(order_id) if order_id else None

        # Handle explicit cancellation/rejection status notifications with 0 exec_qty
        status_lower = fill.status.lower()
        if fill.exec_qty <= 0:
            if record is not None and any(k in status_lower for k in ("취소", "cancel", "거부", "reject")):
                self._cancel_timeout_task(record.order_id)
                record.status = (
                    OrderStatus.REJECTED
                    if any(k in status_lower for k in ("거부", "reject"))
                    else OrderStatus.CANCELLED
                )
                record.updated_at = fill.timestamp
                if (
                    record.side == OrderSide.SELL
                    and record.filled_qty < record.req_qty
                    and symbol not in self.pending_sell_symbols
                ):
                    self._position_monitor.revert_closing(symbol)
            return

        # Ignore duplicate/late 00 frames for orders already marked FILLED
        if record is not None and record.status == OrderStatus.FILLED:
            logger.debug(
                "[%s] Ignoring duplicate WS 00 fill frame for already-FILLED order %s",
                symbol,
                record.order_id,
            )
            return

        if record is None:
            order_id = f"ext_{fill.kiwoom_ord_no}"
            record = OrderRecord(
                order_id=order_id,
                kiwoom_ord_no=fill.kiwoom_ord_no,
                symbol=symbol,
                side=fill.side,
                order_type=OrderType.MARKET if fill.order_price == 0 else OrderType.LIMIT,
                req_price=fill.order_price,
                req_qty=max(fill.order_qty, fill.exec_qty),
                expected_price=fill.order_price or fill.exec_price,
                status=OrderStatus.SUBMITTED,
                created_at=fill.timestamp,
                updated_at=fill.timestamp,
            )
            self._orders[order_id] = record
            self._broker_to_internal[fill.kiwoom_ord_no] = order_id
            self._order_costs[order_id] = (0.0, 0.0)

        # Normalize incremental fill quantity identically for BOTH BUY and SELL orders, whether WS 00
        # sent unit qty (FID 915), cumulative qty (FID 911), or order_qty/unfilled_qty (FID 900/902).
        inc_qty = fill.exec_qty
        if fill.cum_exec_qty is not None and fill.cum_exec_qty > 0:
            if fill.cum_exec_qty <= record.filled_qty:
                logger.debug(
                    "[%s] Ignoring duplicate/stale WS 00 frame (cum_exec_qty=%d <= filled=%d)",
                    symbol,
                    fill.cum_exec_qty,
                    record.filled_qty,
                )
                return
            delta_from_cum = fill.cum_exec_qty - record.filled_qty
            if fill.exec_qty == fill.cum_exec_qty or fill.exec_qty > delta_from_cum:
                inc_qty = delta_from_cum
        elif fill.order_qty > 0 and 0 <= fill.unfilled_qty <= fill.order_qty:
            expected_cum = fill.order_qty - fill.unfilled_qty
            if expected_cum > 0:
                if expected_cum <= record.filled_qty:
                    logger.debug(
                        "[%s] Ignoring duplicate/stale WS 00 frame (expected_cum=%d <= filled=%d)",
                        symbol,
                        expected_cum,
                        record.filled_qty,
                    )
                    return
                delta_from_expected = expected_cum - record.filled_qty
                if (
                    (fill.exec_qty == expected_cum and record.filled_qty > 0)
                    or fill.exec_qty > delta_from_expected
                ):
                    inc_qty = delta_from_expected

        # Hard invariant: order.filled_qty <= order.req_qty for both BUY and SELL
        remaining_order_qty = max(0, record.req_qty - record.filled_qty)
        if remaining_order_qty <= 0:
            return
        inc_qty = min(inc_qty, remaining_order_qty)
        if inc_qty <= 0:
            return

        exec_cfg = self._strategy.execution
        fee_rate = exec_cfg.buy_fee_rate if fill.side == OrderSide.BUY else exec_cfg.sell_fee_rate
        fee_krw = round(fill.exec_price * inc_qty * fee_rate, 2)
        tax_krw = (
            round(fill.exec_price * inc_qty * exec_cfg.sell_tax_rate, 2)
            if fill.side == OrderSide.SELL
            else 0.0
        )

        # Accumulate exact partial fill quantity & weighted average fill price
        prev_qty = record.filled_qty
        new_qty = prev_qty + inc_qty
        record.avg_fill_price = round(
            ((record.avg_fill_price * prev_qty) + (fill.exec_price * inc_qty)) / new_qty,
            4,
        )
        record.filled_qty = new_qty
        record.updated_at = fill.timestamp

        prev_fee, prev_tax = self._order_costs.get(record.order_id, (0.0, 0.0))
        cum_fee = round(prev_fee + fee_krw, 2)
        cum_tax = round(prev_tax + tax_krw, 2)
        self._order_costs[record.order_id] = (cum_fee, cum_tax)

        is_fully_filled = record.filled_qty >= record.req_qty
        record.status = OrderStatus.FILLED if is_fully_filled else OrderStatus.PARTIALLY_FILLED
        if is_fully_filled:
            self._cancel_timeout_task(record.order_id)

        expected_px = record.expected_price or fill.exec_price
        enriched_fill = fill.model_copy(
            update={
                "order_id": record.order_id,
                "symbol": symbol,
                "exec_qty": inc_qty,
                "expected_price": expected_px,
                "slippage_bps": compute_slippage_bps(fill.side, expected_px, fill.exec_price),
                "fee_krw": fee_krw,
                "tax_krw": tax_krw,
            }
        )

        # Sync PositionMonitor (split SELL fills close ONLY when position remaining_qty == 0)
        closed_pos: Position | None = None
        if record.side == OrderSide.BUY:
            self._position_monitor.open_position(
                symbol=symbol,
                quantity=inc_qty,
                entry_avg_price=float(fill.exec_price),
                take_profit_pct=record.take_profit_pct,
                stop_loss_pct=record.stop_loss_pct,
                detection_source=record.detection_source,
                buy_fee_krw=fee_krw,
                opened_at=fill.timestamp,
            )
        else:
            closed_pos = self._position_monitor.apply_sell_fill(
                symbol,
                exec_qty=inc_qty,
                exec_price=float(fill.exec_price),
                exit_reason=record.close_reason,
                sell_fee_krw=fee_krw,
                sell_tax_krw=tax_krw,
                closed_at=fill.timestamp,
            )
            if is_fully_filled and closed_pos is None:
                self._position_monitor.record_external_close(symbol, closed_at=fill.timestamp)
            if closed_pos is not None and closed_pos.realized_pnl_krw is not None:
                self._daily_realized_pnl_krw = round(
                    self._daily_realized_pnl_krw + closed_pos.realized_pnl_krw, 2
                )

        for cb in self._fill_callbacks:
            await cb(record, enriched_fill)
        if closed_pos is not None:
            for ccb in self._closed_callbacks:
                await ccb(closed_pos)

    async def handle_balance_event(self, balance: BalanceEvent) -> None:
        """Synchronize WS `04` (잔고) safely without creating ghost positions.

        Guards:
        1. Ignore `04` whenever any BUY or SELL order is in progress (WS `00` is authoritative).
        2. Ignore `04` when an active position is `CLOSING`.
        3. For an already-`OPEN` position, only update `high_water_mark` (never insert/clobber).
        4. Ignore delayed `04` packets arriving within `balance_post_close_grace_seconds` (default 5s)
           after `CLOSED` so settled sells never resurrect ghost `ws_04_balance` positions.
        """
        symbol = normalize_symbol(balance.symbol)
        existing = self._position_monitor.get(symbol)

        if symbol in self.pending_buy_symbols or symbol in self.pending_sell_symbols:
            logger.debug(
                "[%s] Ignoring WS 04 balance update (qty=%d) while BUY/SELL order is in progress",
                symbol,
                balance.quantity,
            )
            return

        if existing is not None:
            if existing.state != PositionState.OPEN:
                logger.debug(
                    "[%s] Ignoring WS 04 balance update (qty=%d) while position state=%s",
                    symbol,
                    balance.quantity,
                    existing.state.value,
                )
                return
            if balance.quantity > 0 and balance.current_price > 0:
                existing.update_high_water_mark(float(balance.current_price))
            return

        if self._position_monitor.is_recently_closed(
            symbol,
            now=balance.timestamp,
            grace_seconds=self._balance_post_close_grace_seconds,
        ):
            logger.debug(
                "[%s] Ignoring delayed WS 04 balance update (qty=%d) within %.1fs post-close grace",
                symbol,
                balance.quantity,
                self._balance_post_close_grace_seconds,
            )
            return

        if balance.quantity <= 0 or balance.avg_entry_price <= 0:
            return

        self._position_monitor.sync_from_balance(
            symbol=symbol,
            quantity=balance.quantity,
            avg_entry_price=balance.avg_entry_price,
            current_price=float(balance.current_price),
            detection_source="ws_04_balance",
            allow_create=True,
        )

    async def close(self) -> None:
        """Cancel all pending LIMIT timeout tasks cleanly."""
        for task in list(self._timeout_tasks.values()):
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        self._timeout_tasks.clear()
