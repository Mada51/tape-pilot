"""Abstract BaseBroker interface shared by KiwoomBroker and ReplayPaperBroker."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable

from tape_pilot.models.order import (
    AccountSummary,
    FillEvent,
    OrderIntent,
    OrderRecord,
    Position,
)

FillCallback = Callable[[OrderRecord, FillEvent], Awaitable[None]]
PositionClosedCallback = Callable[[Position], Awaitable[None]]


class BaseBroker(ABC):
    """Unified broker execution abstraction for paper/live Kiwoom and offline replay."""

    @property
    @abstractmethod
    def pending_buy_symbols(self) -> set[str]:
        """Return symbols with active unfilled/partially-filled BUY orders."""

    @abstractmethod
    def on_fill(self, handler: FillCallback) -> None:
        """Register an async callback invoked on each order execution fill."""

    @abstractmethod
    def on_position_closed(self, handler: PositionClosedCallback) -> None:
        """Register an async callback invoked when a position transitions to CLOSED."""

    @abstractmethod
    async def submit_order(self, intent: OrderIntent) -> OrderRecord:
        """Submit a risk-approved KRX order intent."""

    @abstractmethod
    async def amend_order(
        self,
        order_id: str,
        *,
        new_price: int,
        new_qty: int | None = None,
    ) -> OrderRecord:
        """Amend an active unfilled order's limit price (and optionally quantity)."""

    @abstractmethod
    async def cancel_order(self, order_id: str) -> OrderRecord:
        """Cancel an active unfilled or partially filled order."""

    @abstractmethod
    async def get_account_summary(self) -> AccountSummary:
        """Return current deposit & available cash summary."""

    @abstractmethod
    def get_positions(self) -> dict[str, Position]:
        """Return currently open/closing positions."""

    @abstractmethod
    async def reconcile_on_startup(self) -> tuple[AccountSummary, dict[str, Position]]:
        """Sync cash and pre-existing holdings before trading begins."""

    async def close(self) -> None:  # noqa: B027
        """Clean up background timeout tasks on shutdown."""
