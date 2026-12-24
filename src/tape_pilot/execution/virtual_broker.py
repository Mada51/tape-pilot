"""Real-time Shadow VirtualBroker executing local fills against live 0B/0D orderbook feeds.

Used when `execution.backend == "virtual"` (e.g. pairing a real-account read-only
data stream `market_data_source="real_readonly"` with zero-risk local virtual fills,
or running after-hours/NXT strategy validation without Kiwoom mock order APIs).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from tape_pilot.config import ExecutionBackend, StrategyConfig
from tape_pilot.execution.paper_broker import ReplayPaperBroker
from tape_pilot.models.decision import OrderType
from tape_pilot.models.market import ExchangeType
from tape_pilot.models.order import (
    OrderIntent,
    OrderRecord,
    OrderSide,
    OrderStatus,
)
from tape_pilot.models.symbol import normalize_symbol
from tape_pilot.risk.position_monitor import PositionMonitor


class VirtualShadowBroker(ReplayPaperBroker):
    """Shadow-mode real-time virtual broker driven by live Kiwoom 0B/0D market streams.

    Shares the exact orderbook matching, slippage_bps, KRX fee/tax accounting,
    and callback contract of ReplayPaperBroker while running completely locally
    without any order REST/WS connection (`trade_rest=None`, `trade_ws=None`).
    """

    backend_name: str = ExecutionBackend.VIRTUAL.value
    is_shadow_mode: bool = True

    def __init__(
        self,
        *,
        strategy: StrategyConfig,
        position_monitor: PositionMonitor,
        initial_cash_krw: int | None = None,
    ) -> None:
        super().__init__(
            strategy=strategy,
            position_monitor=position_monitor,
            initial_cash_krw=initial_cash_krw,
        )

    async def submit_order(
        self,
        intent: OrderIntent,
        *,
        now: datetime | None = None,
    ) -> OrderRecord:
        """Submit and immediately match (or rest if unfilled LIMIT) a local shadow order."""
        ts = now or datetime.now(UTC)
        sym = normalize_symbol(intent.symbol)
        if intent.side == OrderSide.SELL and sym in self.pending_sell_symbols:
            raise ValueError(
                f"[{sym}] Duplicate SELL rejected while resting virtual sell order is already active"
            )
        if intent.side == OrderSide.SELL and sym in self.pending_buy_symbols:
            raise ValueError(
                f"[{sym}] Early SELL rejected while resting virtual buy order is still in progress"
            )
        order_id = f"virt_{uuid.uuid4().hex[:10]}"
        broker_no = f"VIRTUAL-{uuid.uuid4().hex[:8].upper()}"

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
